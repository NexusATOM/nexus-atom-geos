"""Run one registered shared-proposal pilot through the real APL dispatch adapter.

Private output contains oracle data. Export only separately allowlisted evidence.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from nexus_atom_agents import BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_agents.nooa_codex import CodexNOOAClient
from nexus_atom_translation import Source, TranslationRequest
from nexus_atom_translation.evidence_workflow import EvidenceTranslationBackend

from nexus_atom_geos.complexity.reference import source_path
from nexus_atom_geos.mechanism.agents import EvidenceRuntime
from nexus_atom_geos.mechanism.model import MechanismModel
from nexus_atom_geos.mechanism.registration import specification
from nexus_atom_geos.ppm.reference import REVISION
from nexus_atom_geos.ppm.study import fingerprint
from nexus_atom_geos.research_study import load


async def main(args):
    spec = load(args.manifest)
    if spec != specification(args.workspace):
        raise ValueError("Frozen implementation or pilot configuration changed")
    if importlib.metadata.version("nooa") != spec["nooa_version"]:
        raise ValueError("NOOA version changed")
    if args.runtime == "nooa" and datetime.now(UTC) >= datetime.fromisoformat(
        spec["start_cutoff_utc"]
    ):
        raise ValueError("Registered evening start cutoff reached")
    trial = next(t for t in spec["trials"] if t["id"] == args.trial)
    output = args.output / ("live" if args.runtime == "nooa" else "offline") / trial["id"]
    output.mkdir(parents=True, exist_ok=False)
    (output / "registration.json").write_bytes(args.manifest.read_bytes())
    config = dict(registration_sha256=fingerprint(spec), trial=trial)
    ledger = CallLedger(output / "calls.sqlite", max_calls=4, configuration=config)
    physical = CallLedger(output / "physical.sqlite", max_calls=4, configuration=config)
    summary = dict(
        trial=trial,
        registration_sha256=fingerprint(spec),
        status="running",
        accepted=False,
        coordinator_runtime="scripted FunctionModel through pinned APL",
        candidate_runtime="NOOA evidence worker",
        candidate_origin=spec["cases"][trial["case"]]["origin"],
        live_model_result=args.runtime == "nooa",
    )
    (output / "trial.json").write_text(json.dumps(summary, indent=2))
    started = time.monotonic()
    try:
        limits = spec["limits"]
        initial = (
            args.workspace / "nexus-atom-geos" / spec["cases"][trial["case"]]["path"]
        ).read_text()
        if args.runtime == "nooa":
            native = CodexRuntime(
                spec["requested_model"],
                reasoning=spec["reasoning"],
                max_calls=4,
                timeout=limits["call_seconds"],
                protected_paths=tuple(args.protected_path)
                + (args.workspace.resolve(), args.output.resolve(), args.inspection_dir.resolve()),
            )
            client = CodexNOOAClient(
                spec["requested_model"],
                directory=output / "inference",
                transport=BudgetedRuntime(native, physical),
            )
        else:
            from nooa.unifiedllm import FakeLLMClient

            client = FakeLLMClient.with_code_responses(
                [
                    json.dumps(
                        dict(
                            rationale="Offline scripted qualification only",
                            constraints=[],
                            source=initial,
                            probes=[
                                dict(
                                    precision="float32",
                                    pattern="discontinuous",
                                    order=5,
                                    cx=0.2,
                                    cy=0.15,
                                    mass_mode=False,
                                    mass_scale=1.0,
                                    background=0.1,
                                    amplitude=0.9,
                                    seed=0,
                                )
                            ]
                            if step == 0
                            else [],
                        )
                    )
                    for step in range(4)
                ]
            )
        base = Path(sys.base_prefix)
        model = MechanismModel(
            inspection_dir=args.inspection_dir,
            python=base / "Resources/Python.app/Contents/MacOS/Python",
            python_base=base,
            site_packages=args.site_packages,
        )
        backend = EvidenceTranslationBackend(
            "shared-proposal-jax",
            BudgetedRuntime(EvidenceRuntime(client), ledger),
            initial_source=initial,
            interface=spec["interface"],
            arm=trial["arm"],
        )
        source = source_path("fv_tp_2d")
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
                sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                revision=REVISION,
            ),
        )
        path = args.apl_demo
        if path is None:
            installed = importlib.util.find_spec("nexus_atom_translation")
            if installed is None or installed.origin is None:
                raise ValueError("Install the platform source checkout or supply --apl-demo")
            path = Path(installed.origin).parents[2] / "examples/translation/apl_demo.py"
        if not path.is_file():
            raise ValueError("Supply --apl-demo from the platform source checkout")
        module_spec = importlib.util.spec_from_file_location("mechanism_apl", path)
        demo = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(demo)
        async with asyncio.timeout(limits["wall_seconds"]):
            report = await demo.main(
                args.workspace / "Stateful-Orchestration",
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
            error=result["error"],
            apl_revision=report["apl_revision"],
        )
    except BaseException as exc:
        summary.update(status="driver_failed", error_type=type(exc).__name__, error=str(exc)[:2000])
        raise
    finally:
        summary.update(
            elapsed_seconds=time.monotonic() - started,
            ledger=ledger.snapshot(),
            physical_ledger=physical.snapshot(),
        )
        (output / "trial.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(trial=trial["id"], accepted=summary["accepted"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "manifest", "output", "inspection-dir", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, help="APL demo in the platform source checkout")
    parser.add_argument("--trial", required=True)
    parser.add_argument("--runtime", choices=("nooa", "offline-nooa"), default="offline-nooa")
    parser.add_argument("--protected-path", type=Path, action="append", required=True)
    asyncio.run(main(parser.parse_args()))
