"""Replay an exported final candidate against frozen Fortran checks, without inference.

Requires the documented Linux/macOS JAX/Fortran environment. Read the exported source
and inspection record before execution. Fresh output contains private oracle data.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_hpc.sandbox import native_python

from nexus_atom_geos.fillz.reference import verified_source as fillz_source
from nexus_atom_geos.fillz.study import IsolatedFillzStudyModel
from nexus_atom_geos.fillz.study import frozen_splits as fillz_splits
from nexus_atom_geos.ppm.reference import verified_source as ppm_source
from nexus_atom_geos.ppm.study import IsolatedPPMStudyModel, fingerprint
from nexus_atom_geos.ppm.study import frozen_splits as ppm_splits
from nexus_atom_geos.research_study import load, specification


async def main(args):
    spec = load(args.manifest)
    summary = json.loads((args.export / "summary.json").read_text())
    if (
        summary["registration_sha256"] != fingerprint(spec)
        or summary["trial"] not in spec["trials"]
    ):
        raise ValueError("Candidate export does not match the registration")
    candidate = (args.export / "candidate.py").read_bytes()
    if hashlib.sha256(candidate).hexdigest() != summary["artifact_sha256"]["candidate.py"]:
        raise ValueError("Exported candidate hash mismatch")
    expected = specification(
        study_id=spec["study_id"],
        repeats=max(t["repeat"] for t in spec["trials"]),
        ppm_pilot=spec["ppm_scope"] == "pilot",
    )
    if spec != expected:
        raise ValueError("Installed evaluator differs from the registration")
    base = Path(sys.base_prefix)
    runtime = dict(
        python=native_python(),
        python_base=base,
        site_packages=args.site_packages,
    )
    kernel = summary["trial"]["kernel"]
    if kernel == "ppm":
        model = IsolatedPPMStudyModel(*ppm_splits(pilot=spec["ppm_scope"] == "pilot"), **runtime)
        source = ppm_source()
    else:
        model = IsolatedFillzStudyModel(*fillz_splits(), **runtime)
        source = fillz_source()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "candidate.py").write_bytes(candidate)
    (output / model.source_name).write_text(source)
    result = {
        "kind": "fixed-candidate-replay",
        "model_calls": 0,
        "registration_sha256": fingerprint(spec),
        "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "split": args.split,
        "status": "running",
        "counts_as_new_agent_trial": False,
    }
    try:
        evaluate = model.validate if args.split == "heldout" else model.validate_development
        async with asyncio.timeout(300):
            result["evaluation"] = await evaluate(
                output, 300, SimpleNamespace(output_name="candidate.py")
            )
        result["status"] = "completed"
    except BaseException as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        (output / "replay.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["development", "heldout"], default="heldout")
    asyncio.run(main(parser.parse_args()))
