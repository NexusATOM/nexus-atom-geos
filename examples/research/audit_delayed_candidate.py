"""Post-hoc numerical audit of an unchanged, inspection-timeout candidate.

Never changes the registered outcome and never calls an inference provider.
The explicit inspection JSON must bind the already generated candidate hash.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_geos.fillz.reference import verified_source as fillz_source
from nexus_atom_geos.fillz.study import IsolatedFillzStudyModel
from nexus_atom_geos.fillz.study import frozen_splits as fillz_splits
from nexus_atom_geos.ppm.reference import verified_source as ppm_source
from nexus_atom_geos.ppm.study import IsolatedPPMStudyModel
from nexus_atom_geos.ppm.study import frozen_splits as ppm_splits


async def main(args):
    trial = json.loads((args.trial_root / "trial.json").read_text())
    if "inspection was not recorded" not in (trial.get("error") or ""):
        raise ValueError("This audit is restricted to inspection-timeout trials")
    candidates = list(args.trial_root.glob("component/experiments/*/development-1/candidate.py"))
    if len(candidates) != 1:
        raise ValueError("Expected one exact generated candidate")
    candidate = candidates[0].read_bytes()
    digest = hashlib.sha256(candidate).hexdigest()
    inspection = json.loads(args.inspection.read_text())
    if (
        inspection.get("sha256") != digest
        or inspection.get("decision") != "execute"
        or not inspection.get("reviewer")
        or not inspection.get("notes")
    ):
        raise ValueError("Explicit hash-bound inspection required")
    args.output.mkdir(parents=True, exist_ok=False)
    base = Path(sys.base_prefix)
    options = dict(
        python=base / "Resources/Python.app/Contents/MacOS/Python",
        python_base=base,
        site_packages=args.site_packages,
    )
    task = trial["trial"]["kernel"]
    if task == "ppm":
        model = IsolatedPPMStudyModel(*ppm_splits(), **options)
        source = ppm_source()
    elif task == "fillz":
        model = IsolatedFillzStudyModel(*fillz_splits(), **options)
        source = fillz_source()
    else:
        raise ValueError("Unsupported task")
    result = dict(
        original_trial=trial["trial"],
        original_registration_sha256=trial["registration_sha256"],
        original_accepted=trial["accepted"],
        original_error=trial["error"],
        candidate_sha256=digest,
        classification="post-hoc delayed numerical audit; excluded from registered completion results",
        live_model_calls=0,
        inspection=inspection,
    )
    for name in ("development", "heldout"):
        directory = args.output / name
        directory.mkdir()
        (directory / "candidate.py").write_bytes(candidate)
        (directory / "source.f90").write_text(source)
        method = model.validate_development if name == "development" else model.validate
        report = await method(directory, 300, SimpleNamespace(output_name="candidate.py"))
        (directory / "validation.json").write_text(json.dumps(report, indent=2))
        result[name] = report
        if not report["passed"]:
            break
    (args.output / "audit.json").write_text(json.dumps(result, indent=2))
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("development", "heldout", "inspection")}
        )
    )
    print(
        "DEVELOPMENT",
        result["development"]["passed"],
        "HELDOUT",
        result.get("heldout", {}).get("passed"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial-root", "inspection", "output", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
