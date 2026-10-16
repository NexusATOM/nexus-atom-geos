"""Post-hoc development-only audit of an unchanged, generated PPM proposal.

This is zero-call numerical evidence, not a new agent trial or a replacement
for the registered result. Generated source requires an explicit inspection.
The output directory contains private Fortran oracle data; publish only audit.json.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_geos.ppm.reference import verified_source
from nexus_atom_geos.ppm.study import IsolatedPPMStudyModel, frozen_splits
from nexus_atom_geos.research_study import load


async def main(args):
    spec = load(args.manifest)
    summary = json.loads((args.export / "summary.json").read_text())
    if (
        summary["registration_sha256"] != json.loads(args.manifest.read_text())["sha256"]
        or summary["trial"] not in spec["trials"]
        or summary["trial"]["kernel"] != "ppm"
    ):
        raise ValueError("Export does not match the registered PPM trial")
    record_path = args.export / "agent-1-generate.json"
    record_bytes = record_path.read_bytes()
    if hashlib.sha256(record_bytes).hexdigest() != summary["artifact_sha256"][record_path.name]:
        raise ValueError("Generated proposal artifact hash mismatch")
    proposal = json.loads(record_bytes)["proposal"]["source"]
    digest = hashlib.sha256(proposal.encode()).hexdigest()
    inspection = json.loads(args.inspection.read_text())
    if (
        inspection.get("sha256") != digest
        or inspection.get("decision") != "execute"
        or not inspection.get("reviewer")
        or not inspection.get("notes")
    ):
        raise ValueError("Explicit hash-bound source inspection required")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "candidate.py").write_text(proposal)
    (output / "source.f90").write_text(verified_source())
    base = Path(sys.base_prefix)
    model = IsolatedPPMStudyModel(
        *frozen_splits(pilot=spec["ppm_scope"] == "pilot"),
        python=base / "Resources/Python.app/Contents/MacOS/Python",
        python_base=base,
        site_packages=args.site_packages,
    )
    result = {
        "kind": "posthoc-pre-review-development-audit",
        "trial_id": summary["trial"]["id"],
        "registration_sha256": summary["registration_sha256"],
        "pre_review_candidate_sha256": digest,
        "final_candidate_sha256": summary["artifact_sha256"]["candidate.py"],
        "model_calls": 0,
        "counts_as_new_agent_trial": False,
        "inspection": {"sha256": digest, "reviewer": inspection["reviewer"]},
    }
    try:
        async with asyncio.timeout(300):
            report = await model.validate_development(
                output, 300, SimpleNamespace(output_name="candidate.py")
            )
        result["evaluation"] = {
            key: report[key] for key in ("passed", "cases", "max_absolute_error", "split_sha256")
        }
        result["evaluation"]["failed_cases_count"] = len(report["failed_cases"])
        result["status"] = "completed"
    except BaseException as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--inspection", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
