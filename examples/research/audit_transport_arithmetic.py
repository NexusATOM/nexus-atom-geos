"""Post-hoc controlled arithmetic mutation; never part of agent success counts.

Change only the two transverse flux-divergence expressions in a previously
inspected candidate. Compare control and mutant against identical frozen inputs.
No inference is invoked, and no original trial artifact is modified.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_geos.complexity.reference import verified_source
from nexus_atom_geos.complexity.study import IsolatedComplexityModel

EXPECTED = "03ddf313c9a30498ee62f55feabaa51a6448a210f278513656863b3a3f323a5b"
REPLACEMENTS = {
    "q_i = (q[:, 3:-3] + fyy[:, :-1]) - fyy[:, 1:]": "q_i = q[:, 3:-3] + cy * (fy_inner[:, :-1] - fy_inner[:, 1:])",
    "q_j = (q[3:-3, :] + fx1[:-1, :]) - fx1[1:, :]": "q_j = q[3:-3, :] + cx * (fx_inner[:-1, :] - fx_inner[1:, :])",
}


async def main(args):
    original = args.candidate.read_text()
    if hashlib.sha256(original.encode()).hexdigest() != EXPECTED:
        raise ValueError("Audit binds one previously inspected candidate, not arbitrary code")
    mutant = original
    for old, new in REPLACEMENTS.items():
        if mutant.count(old) != 1:
            raise ValueError("Mutation site mismatch")
        mutant = mutant.replace(old, new)
    args.output.mkdir(parents=True, exist_ok=False)
    base = Path(sys.base_prefix)
    model = IsolatedComplexityModel(
        "fv_tp_2d",
        python=base / "Resources/Python.app/Contents/MacOS/Python",
        python_base=base,
        site_packages=args.site_packages,
    )
    manifest = dict(
        kind="post-hoc controlled arithmetic audit",
        live_model_calls=0,
        source_candidate_sha256=EXPECTED,
        mutation_sha256=hashlib.sha256(mutant.encode()).hexdigest(),
        replacements=REPLACEMENTS,
        split_manifest=model.manifest,
        scope="Both frozen splits, both precisions; not a registered agent trial",
        hypothesis="Factoring transverse flux divergence can alter numerical outputs despite algebraic equivalence",
        inspection="Supervising assistant inspected the complete base source and these two arithmetic-only replacements",
    )
    # Freeze the complete manipulation and datasets before evaluating either version.
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    reports = {}
    for variant, source in [("control", original), ("factored", mutant)]:
        reports[variant] = {}
        for split in ("development", "heldout"):
            directory = args.output / variant / split
            directory.mkdir(parents=True)
            (directory / "candidate.py").write_text(source)
            (directory / "source.f90").write_text(verified_source("fv_tp_2d"))
            validate = model.validate_development if split == "development" else model.validate
            report = await validate(directory, 300, SimpleNamespace(output_name="candidate.py"))
            (directory / "validation.json").write_text(json.dumps(report, indent=2))
            reports[variant][split] = report
            print(
                variant,
                split,
                report["passed"],
                len(report["failed_cases"]),
                report["max_absolute_error"],
                flush=True,
            )
    (args.output / "audit.json").write_text(
        json.dumps(dict(manifest=manifest, reports=reports), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidate", "output", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
