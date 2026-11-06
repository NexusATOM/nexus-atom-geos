"""Small, source-pinned GEOS Fortran oracle smoke test for Explore/ADAPT.

This is an environment probe, not a translation acceptance experiment. It
compiles one driver per task and precision, runs one registered development
case, checks the independent task invariants, and records source/toolchain
hashes without publishing the numerical input arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from nexus_atom_geos.new_transfer import reference, validation


def run(output: Path, *, tasks: tuple[str, ...]) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    compiler = subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0]
    records = []
    for task in tasks:
        for precision in ("float32", "float64"):
            case = next(c for c in validation.cases(task) if c["precision"] == precision)
            binary = reference.build(output / f"{task}-{precision}", task=task,
                                     precision=precision)
            result = reference.run(binary, case)
            row = {"id": case["id"], "candidate": result.tolist(), "dtype": precision}
            expected = {"id": case["id"], "values": result.tolist()}
            check = validation.compare([row], [expected], [case])
            if not check["passed"]:
                raise RuntimeError(f"Fortran smoke invariant failed: {task}/{precision}")
            records.append({
                "task": task,
                "precision": precision,
                "case_id": case["id"],
                "case_sha256": hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest(),
                "source_sha256": hashlib.sha256(reference.extract(task).encode()).hexdigest(),
                "upstream_sha256": hashlib.sha256(reference.verified_source(task).encode()).hexdigest(),
                "output_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
                "output_shape": list(result.shape),
                "invariants_passed": True,
            })
    receipt = {
        "schema": "atom-geos-explore-oracle-probe-v1",
        "claim_scope": "Fortran toolchain and selected routine-level invariants only; no JAX translation evaluated",
        "host": platform.node(),
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "compiler": compiler,
        "records": records,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=reference.TASKS, action="append")
    args = parser.parse_args()
    report = run(args.output, tasks=tuple(args.task or reference.TASKS))
    print(json.dumps({"host": report["host"], "cases": len(report["records"])}))
