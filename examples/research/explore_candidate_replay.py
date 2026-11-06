"""Replay an inspected, fixed JAX candidate against pinned GEOS Fortran on Explore.

This is a portability check, not a new agent-generated translation. Inspect the
candidate and verify its expected SHA-256 before running this script. The
receipt excludes numerical inputs and outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import jax
import numpy as np

from nexus_atom_geos.new_transfer import reference, validation


def run(candidate: Path, *, expected_sha256: str, task: str, output: Path) -> dict:
    source = candidate.read_bytes()
    actual_sha256 = hashlib.sha256(source).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError("Candidate SHA-256 does not match inspected artifact")
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("fixed_geos_candidate", candidate)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load candidate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compute = module.checked_compute
    cases = list(validation.cases(task, heldout=True))
    binaries = {
        precision: reference.build(output / f"fortran-{precision}", task=task,
                                   precision=precision)
        for precision in validation.TOLERANCES
    }
    rows, expected, timings = [], [], []
    for case in cases:
        inputs = [np.asarray(case[name], dtype=case["precision"])
                  for name in validation.INPUTS[task]]
        keywords = {name: case[name] for name in validation.KEYWORDS[task]}
        started = time.perf_counter()
        observed = np.asarray(compute(*inputs, **keywords))
        candidate_seconds = time.perf_counter() - started
        started = time.perf_counter()
        oracle = reference.run(binaries[case["precision"]], case)
        fortran_seconds = time.perf_counter() - started
        rows.append({"id": case["id"], "candidate": observed.tolist(),
                     "dtype": case["precision"]})
        expected.append({"id": case["id"], "values": oracle.tolist()})
        timings.append({"id": case["id"], "candidate_seconds": candidate_seconds,
                        "fortran_driver_seconds": fortran_seconds})
    check = validation.compare(rows, expected, cases)
    receipt = {
        "schema": "atom-geos-explore-fixed-replay-v1",
        "claim_scope": "Fixed locally accepted JAX candidate, independent held-out routine cases; timings include Python/JAX startup and Fortran driver overhead and are not kernel benchmarks",
        "host": platform.node(),
        "python": sys.version,
        "jax": jax.__version__,
        "jax_devices": [str(device) for device in jax.devices()],
        "numpy": np.__version__,
        "task": task,
        "candidate_sha256": actual_sha256,
        "source_sha256": hashlib.sha256(reference.extract(task).encode()).hexdigest(),
        "evaluation": check,
        "timings": timings,
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"task": task, "cases": check["cases"],
                      "passed": check["passed"],
                      "max_absolute_error": check["max_absolute_error"]}))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--task", choices=reference.TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.candidate, expected_sha256=args.sha256,
                 task=args.task, output=args.output)
    if not result["evaluation"]["passed"]:
        raise SystemExit(1)
