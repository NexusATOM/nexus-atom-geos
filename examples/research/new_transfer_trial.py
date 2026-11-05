"""Run a newly selected GEOS routine with repairable candidate-screen feedback."""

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

from nexus_atom_geos.fillz.study import fingerprint
from nexus_atom_geos.inspected_feedback import InspectedFeedbackModel
from nexus_atom_geos.new_transfer import reference
from nexus_atom_geos.new_transfer.registration import registration
from nexus_atom_geos.new_transfer.study import IsolatedNewTransferModel
from nexus_atom_geos.nooa_translation import GEOSTranslationRuntime
from nexus_atom_geos.research_study import load


async def main(args):
    spec = load(args.manifest)
    expected = registration(
        study_id=spec["study_id"], lessons=tuple(args.lesson),
        model=spec["inference"]["requested_model"],
        reasoning=spec["inference"]["reasoning"],
        repeats=max(t["repeat"] for t in spec["trials"]),
        apl_checkout=args.apl_checkout, apl_demo=args.apl_demo,
    )
    if spec != expected:
        raise ValueError("Frozen registration differs from code, source, lessons or settings")
    trial = next((t for t in spec["trials"] if t["id"] == args.trial), None)
    if trial is None:
        raise ValueError("Unknown trial")
    task, condition = trial["task"], trial["condition"]
    output = args.output.resolve() / args.runtime / trial["id"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "registration.json").write_bytes(args.manifest.read_bytes())
    source_dir = output / "input-source"
    source_dir.mkdir()
    source = source_dir / "source.f90"
    source.write_text(reference.extract(task))
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha != spec["tasks"][task]["source_sha256"]:
        raise ValueError("Pinned source changed")
    if condition.startswith("memory"):
        count = int(condition[-1])
        guidance = {"generate": spec["memory_guidance"][condition]}
        binding = {
            "status": "experimental-unapproved", "lesson_ids":
            [r["id"] for r in spec["memory"][:count]],
            "guidance_sha256": fingerprint(guidance),
        }
    elif condition == "neutral":
        guidance = {"generate": spec["neutral_guidance"]}
        binding = {"status": "neutral-control", "lesson_ids": [],
                   "guidance_sha256": fingerprint(guidance)}
    else:
        guidance = {}
        binding = {"status": "none", "lesson_ids": [],
                   "guidance_sha256": fingerprint(guidance)}
    (output / "guidance-binding.json").write_text(json.dumps(binding, indent=2))
    limits = spec["per_trial_limits"]
    ledger = CallLedger(
        output / "calls.sqlite", max_calls=limits["calls"],
        configuration={"registration_sha256": fingerprint(spec), "trial": trial,
                       "guidance_binding": binding, "runtime": args.runtime},
    )
    physical_ledger = None
    summary = {
        "schema": "atom-geos-new-transfer-trial-v1", "trial": trial,
        "registration_sha256": fingerprint(spec), "guidance_binding": binding,
        "candidate_runtime": args.runtime, "accepted": False, "status": "preparing",
    }
    started = time.monotonic()
    try:
        base = Path(sys.base_prefix)
        model = IsolatedNewTransferModel(
            task, python=base / "Resources/Python.app/Contents/MacOS/Python",
            python_base=base, site_packages=args.site_packages,
        )
        if args.runtime == "nooa":
            if not args.protected_path or args.inspection_dir is None:
                raise ValueError("Live trial requires protected paths and inspection")
            args.inspection_dir.mkdir(parents=True, exist_ok=True)
            model = InspectedFeedbackModel(
                model, args.inspection_dir.resolve(), inspection_timeout_seconds=None
            )
            transport = CodexRuntime(
                spec["inference"]["requested_model"],
                reasoning=spec["inference"]["reasoning"],
                max_calls=limits["calls"], timeout=None,
                protected_paths=tuple(args.protected_path) + (
                    args.output.resolve(), args.inspection_dir.resolve(),
                    args.manifest.resolve(), *(p.resolve() for p in args.lesson),
                    Path(__file__).resolve().parents[2].parent,
                ),
            )
            if importlib.metadata.version("nooa") != spec["inference"]["nooa_version"]:
                raise ValueError("NOOA version changed")
            physical_ledger = CallLedger(
                output / "inference-calls.sqlite", max_calls=limits["calls"],
                configuration={"registration_sha256": fingerprint(spec),
                               "trial": trial, "guidance_binding": binding,
                               "layer": "physical-inference"},
            )
            client = TransportNOOAClient(
                spec["inference"]["requested_model"], directory=output / "inference",
                transport=BudgetedRuntime(transport, physical_ledger),
            )
        elif args.runtime == "offline-nooa":
            from nooa.unifiedllm import FakeLLMClient

            bad = {"source": "import jax.numpy as jnp\n"
                             "def checked_compute(q,*args,**kw): return jnp.zeros_like(q)"}
            review = {"review": "Scripted negative control; no model reasoning."}
            responses = []
            for _ in range(limits["candidates"]):
                responses.extend((json.dumps(bad), json.dumps(review),
                                  json.dumps(review), json.dumps(bad)))
            client = FakeLLMClient.with_code_responses(responses)
        else:
            raise ValueError("Unsupported runtime")
        runtime = GEOSTranslationRuntime(client)
        backend = AgenticTranslationBackend(
            "registered-new-transfer", BudgetedRuntime(runtime, ledger),
            interface=spec["tasks"][task]["interface"] + (
                " Start from the supplied Fortran; do not reuse a prior JAX candidate. "
                "Experimental memory is a hypothesis to check against source, "
                "never authority over it. Independent compiled-Fortran and physical "
                "checks determine acceptance."
            ),
            reviewers=("specialist", "adversarial"),
            max_candidates=limits["candidates"],
            max_output_tokens=limits["max_output_tokens"],
            role_guidance=guidance,
        )
        provenance = json.loads(
            (reference.source_path(task).parent / "provenance.json").read_text()
        )
        request = TranslationRequest(
            request_id=trial["id"], idempotency_key=trial["id"],
            apl_run_id=spec["study_id"], model=model.name, backend=backend.name,
            validation_policy=model.policy, wall_seconds=limits["wall_seconds"],
            source=Source(path=source.name, sha256=source_sha,
                          revision=provenance["revision"]),
        )
        module_spec = importlib.util.spec_from_file_location(
            "new_transfer_apl_trial", args.apl_demo
        )
        demo = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(demo)
        summary["apl_dispatch_sha256"] = hashlib.sha256(args.apl_demo.read_bytes()).hexdigest()
        summary["environment"] = {
            "python": sys.version,
            "geos_commit": subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parents[2]),
                 "rev-parse", "HEAD"], text=True
            ).strip(),
            "apl_revision": subprocess.check_output(
                ["git", "-C", str(args.apl_checkout), "rev-parse", "HEAD"], text=True
            ).strip(),
        }
        summary["status"] = "running"
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
        async with asyncio.timeout(limits["wall_seconds"]):
            report = await demo.main(
                args.apl_checkout, output, request=request, source=source,
                models={model.name: model}, backends={backend.name: backend},
                require_validated=False, candidate_runtime=args.runtime,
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
        summary.update(status="driver_failed", error_type=type(exc).__name__,
                       error=str(exc)[:2000])
        raise
    finally:
        summary["elapsed_seconds_including_inspection"] = time.monotonic() - started
        summary["ledger"] = ledger.snapshot()
        summary["physical_inference_ledger"] = (
            physical_ledger.snapshot() if physical_ledger else None
        )
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"trial": trial["id"], "accepted": summary["accepted"],
                      "output": str(output)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--lesson", type=Path, action="append", required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--runtime", choices=("offline-nooa", "nooa"),
                        default="offline-nooa")
    parser.add_argument("--protected-path", type=Path, action="append", default=[])
    parser.add_argument("--inspection-dir", type=Path)
    asyncio.run(main(parser.parse_args()))
