"""Compile original fillz and check conservation; invokes no model or target port."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from nexus_atom_geos.fillz.reference import verified_source
from nexus_atom_geos.fillz.validation import cases, compare, reference_run


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "kind": "original-fillz-reference-qualification",
        "live_model_calls": 0,
        "source_sha256": hashlib.sha256(verified_source().encode()).hexdigest(),
        "splits": {},
    }
    for heldout in (False, True):
        name = "heldout" if heldout else "development"
        directory = output / name
        directory.mkdir()
        specs = list(cases(heldout=heldout))
        (directory / "cases.json").write_text(json.dumps(specs, allow_nan=False))
        reference = reference_run(directory, specs)
        rows = [
            {"id": r["id"], "candidate": r["values"], "dtype": c["precision"]}
            for r, c in zip(reference, specs, strict=True)
        ]
        report = compare(rows, reference, specs)
        clipped = [
            {"id": c["id"], "candidate": np.maximum(c["q"], 0).tolist(), "dtype": c["precision"]}
            for c in specs
        ]
        negative = compare(clipped, reference, specs)
        if not report["passed"] or negative["passed"]:
            raise RuntimeError("Reference qualification or negative control failed")
        summary["splits"][name] = {
            "cases": len(specs),
            "reference_conservation_passed": report["passed"],
            "naive_clipping_rejected": not negative["passed"],
            "clipping_conservation_failures": len(negative["conservation_failures"]),
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args().output.resolve())
