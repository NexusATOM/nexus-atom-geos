"""Run one preregistered learning-transfer trial through the APL state machine.

Live output contains private APL execution traces and oracle arrays. Keep the
output tree local; publish only reviewed summaries and content hashes.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

from nexus_atom_agents import BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_agents.nooa_codex import TransportNOOAClient
from nexus_atom_translation import Source, TranslationRequest
from nexus_atom_translation.agentic import AgenticTranslationBackend

from nexus_atom_geos.evidence_learning import bind_guidance_for_run
from nexus_atom_geos.fill2d.study import IsolatedFill2DModel
from nexus_atom_geos.fillz.reference import DATA, verified_source
from nexus_atom_geos.fillz.study import IsolatedFillzStudyModel, fingerprint, frozen_splits
from nexus_atom_geos.learning_transfer import registration
from nexus_atom_geos.nooa_translation import GEOSTranslationRuntime
from nexus_atom_geos.research_study import load

FILLZ_INTERFACE = (
    "checked_compute(q,dp). Translate original fillz to one complete JAX CPU "
    "module, without a prior candidate. q shape (im,km,nq), dp shape (im,km), "
    "km>=2, positive dp. Preserve source-order vertical transfers, including "
    "multi-tracer and insufficient-mass behavior. Return a JAX array shaped like "
    "q in the input precision (float32/float64). No host NumPy kernel arithmetic. "
    "Preserve LGPL provenance and do not claim numerical acceptance."
)

FILL2D_INTERFACE = (
    "checked_compute(q,delp,area). Translate original fv_fill.F90 fill2D to "
    "one complete JAX CPU module from source, without a prior JAX candidate. "
    "Qualified scope: one global nested tile, ng=1, with prepopulated periodic "
    "halos; no MPI exchange is needed after source qt fills the full halo. q and "
    "delp have shape (n+2,m+2,km), area shape (n+2,m+2), n,m>=4, km>=1, "
    "positive delp and area. Physical interior is [1:-1,1:-1,:]. Preserve "
    "the source's sign-sensitive x/y face fluxes and dif=0.25, update only "
    "interior q, and return the full tile with unchanged halos. Preserve input "
    "float32/float64 precision, original face indexing, and LGPL provenance. "
    "No host NumPy kernel arithmetic or claim of numerical acceptance."
)


class InspectedModel:
    """Require a named, hash-bound safety review before executing model output."""

    def __init__(self, model, inspection_dir, *, inspection_timeout_seconds=600):
        self.model, self.inspection_dir = model, inspection_dir
        self.inspection_timeout_seconds = inspection_timeout_seconds

    def __getattr__(self, name):
        return getattr(self.model, name)

    async def validate_development(self, directory, seconds, backend):
        candidate = directory / backend.output_name
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        (self.inspection_dir / f"{digest}.pending.json").write_text(
            json.dumps({"candidate": str(candidate), "sha256": digest})
        )
        approval = self.inspection_dir / f"{digest}.review.json"
        deadline = (
            None if self.inspection_timeout_seconds is None
            else time.monotonic() + min(
                seconds if seconds is not None else self.inspection_timeout_seconds,
                self.inspection_timeout_seconds,
            )
        )
        while not approval.exists():
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Candidate inspection deadline expired")
            await asyncio.sleep(0.5)
        record = json.loads(approval.read_text())
        if (
            record.get("sha256") != digest
            or record.get("decision") != "execute"
            or not record.get("reviewer")
            or not record.get("notes")
        ):
            raise ValueError("Named, hash-bound execution review is required")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
            raise ValueError("Candidate changed after inspection")
        (directory / "inspection.json").write_text(json.dumps(record, indent=2))
        return await self.model.validate_development(directory, seconds, backend)

    async def validate(self, directory, seconds, backend):
        return await self.model.validate(directory, seconds, backend)


async def main(args):
    spec = load(args.manifest)
    expected = registration(
        study_id=spec["study_id"],
        staged=args.lesson,
        model=spec["inference"]["requested_model"],
        apl_checkout=args.apl_checkout,
        apl_demo=args.apl_demo,
        reasoning=spec["inference"]["reasoning"],
        repeats=max(trial["repeat"] for trial in spec["trials"]),
    )
    if spec != expected:
        raise ValueError("Registration differs from pinned source, lesson, code or study settings")
    trial = next((t for t in spec["trials"] if t["id"] == args.trial), None)
    if trial is None:
        raise ValueError("Trial ID is not preregistered")
    output = args.output.resolve() / args.runtime / trial["id"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "registration.json").write_bytes(args.manifest.read_bytes())
    task = trial["task"]
    condition = trial["condition"]
    task_source_sha = spec["tasks"][task]["source_file_sha256"]
    if condition == "strategy":
        role_guidance, binding = bind_guidance_for_run(
            task_source_sha, experimental_staged_path=args.lesson
        )
    elif condition == "neutral":
        role_guidance = {spec["role"]: spec["neutral_guidance"]}
        binding = {
            "status": "neutral-prompt-control",
            "lesson_ids": [],
            "guidance_sha256": fingerprint(role_guidance),
        }
    else:
        role_guidance, binding = bind_guidance_for_run(task_source_sha)
    (output / "guidance-binding.json").write_text(json.dumps(binding, indent=2))
    limits = spec["per_trial_limits"]
    ledger = CallLedger(
        output / "calls.sqlite",
        max_calls=limits["calls"],
        configuration={
            "registration_sha256": fingerprint(spec),
            "trial": trial,
            "guidance_binding": binding,
            "runtime": args.runtime,
        },
    )
    summary = {
        "schema": "atom-geos-transfer-trial-v1",
        "trial": trial,
        "registration_sha256": fingerprint(spec),
        "guidance_binding": binding,
        "candidate_runtime": args.runtime,
        "accepted": False,
        "status": "preparing",
    }
    physical_ledger = None
    started = time.monotonic()
    try:
        base = Path(sys.base_prefix)
        options = {
            "python": base / "Resources/Python.app/Contents/MacOS/Python",
            "python_base": base,
            "site_packages": args.site_packages,
        }
        if task == "fillz":
            model = IsolatedFillzStudyModel(*frozen_splits(), **options)
            source = DATA / "fv_fill.F90"
            interface = FILLZ_INTERFACE
        elif task == "fill2d":
            model = IsolatedFill2DModel(**options)
            source = DATA / "fv_fill.F90"
            interface = FILL2D_INTERFACE
        else:
            raise ValueError("Unknown registered transfer task")
        if hashlib.sha256(source.read_bytes()).hexdigest() != task_source_sha:
            raise ValueError("Pinned source hash changed")
        if source.read_text() != verified_source():
            raise ValueError("Pinned source content changed")
        if args.runtime == "nooa":
            if not args.protected_path or args.inspection_dir is None:
                raise ValueError("Live trials require protected paths and an inspection directory")
            args.inspection_dir.mkdir(parents=True, exist_ok=True)
            model = InspectedModel(model, args.inspection_dir.resolve())
            transport = CodexRuntime(
                spec["inference"]["requested_model"],
                reasoning=spec["inference"]["reasoning"],
                max_calls=limits["calls"],
                timeout=600,
                protected_paths=tuple(args.protected_path)
                + (args.output.resolve(), args.inspection_dir.resolve(), args.manifest.resolve()),
            )
            if importlib.metadata.version("nooa") != spec["inference"]["nooa_version"]:
                raise ValueError("NOOA version changed")
            physical_ledger = CallLedger(
                output / "inference-calls.sqlite",
                max_calls=limits["calls"],
                configuration={
                    "registration_sha256": fingerprint(spec),
                    "trial": trial,
                    "guidance_binding": binding,
                    "layer": "physical-inference",
                },
            )
            client = TransportNOOAClient(
                spec["inference"]["requested_model"],
                directory=output / "inference",
                transport=BudgetedRuntime(transport, physical_ledger),
            )
        elif args.runtime == "offline-nooa":
            from nooa.unifiedllm import FakeLLMClient

            bad = {"source": "import jax.numpy as jnp\ndef checked_compute(q,*args,**kw): return jnp.zeros_like(q)"}
            review = {"review": "Scripted rejection control; no model reasoning occurred."}
            responses = []
            for _ in range(limits["candidates"]):
                responses.extend((json.dumps(bad), json.dumps(review), json.dumps(review), json.dumps(bad)))
            client = FakeLLMClient.with_code_responses(responses)
        else:
            raise ValueError("Unsupported runtime")
        runtime = GEOSTranslationRuntime(client)
        backend = AgenticTranslationBackend(
            "registered-learning-transfer",
            BudgetedRuntime(runtime, ledger),
            interface=interface,
            reviewers=("specialist", "adversarial"),
            max_candidates=limits["candidates"],
            role_guidance=role_guidance,
        )
        provenance = json.loads((DATA / "provenance.json").read_text())
        request = TranslationRequest(
            request_id=trial["id"],
            idempotency_key=trial["id"],
            apl_run_id=spec["study_id"],
            model=model.name,
            backend=backend.name,
            validation_policy=model.policy,
            wall_seconds=limits["wall_seconds"],
            source=Source(
                path=source.name,
                sha256=task_source_sha,
                revision=provenance["revision"],
            ),
        )
        module_spec = importlib.util.spec_from_file_location("platform_apl_trial", args.apl_demo)
        demo = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(demo)
        summary["apl_dispatch_sha256"] = hashlib.sha256(args.apl_demo.read_bytes()).hexdigest()
        summary["environment"] = {
            "python": sys.version,
            "geos_commit": subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[2]), "rev-parse", "HEAD"],
                text=True,
            ).strip(),
            "apl_revision": subprocess.check_output(
                ["git", "-C", str(args.apl_checkout), "rev-parse", "HEAD"], text=True
            ).strip(),
        }
        summary["status"] = "running"
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
        async with asyncio.timeout(limits["wall_seconds"]):
            report = await demo.main(
                args.apl_checkout,
                output,
                request=request,
                source=source,
                models={model.name: model},
                backends={backend.name: backend},
                require_validated=False,
                candidate_runtime=args.runtime,
            )
        result = report["result"]
        summary.update(
            status="terminal",
            accepted=result["candidate_status"] == "validated" and result["target_met"],
            candidate_status=result["candidate_status"],
            execution_status=result["receipt"]["execution_status"],
            error=result["error"],
        )
    except BaseException as exc:
        summary.update(status="driver_failed", error_type=type(exc).__name__, error=str(exc)[:2000])
        raise
    finally:
        summary["elapsed_seconds_including_inspection"] = time.monotonic() - started
        summary["ledger"] = ledger.snapshot()
        summary["physical_inference_ledger"] = (
            physical_ledger.snapshot() if physical_ledger else None
        )
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"trial": trial["id"], "accepted": summary["accepted"], "output": str(output)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--runtime", choices=["offline-nooa", "nooa"], default="offline-nooa")
    parser.add_argument("--protected-path", type=Path, action="append", default=[])
    parser.add_argument("--inspection-dir", type=Path)
    asyncio.run(main(parser.parse_args()))
