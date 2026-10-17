"""Repeat the frozen PPM benchmark in balanced candidate order.

This is a post-trial sensitivity analysis, not a new model-generated trial.
Each child run retains its own Fortran and JAX measurement files.
"""

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name("benchmark_ppm.py")
    baseline_sha = digest(args.baseline)
    optimized_sha = digest(args.optimized)
    order = ("baseline-first", "optimized-first") * 3
    runs = []
    for index, direction in enumerate(order, 1):
        left, right = (
            (args.baseline, args.optimized)
            if direction == "baseline-first"
            else (args.optimized, args.baseline)
        )
        root = output / f"run-{index:02d}"
        command = [
            sys.executable,
            str(script),
            "--baseline",
            str(left),
            "--final",
            str(right),
            "--site-packages",
            str(args.site_packages),
            "--output",
            str(root),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        report = json.loads((root / "summary.json").read_text())
        if set(report["candidate_sha256"].values()) != {baseline_sha, optimized_sha}:
            raise ValueError("Benchmark candidate identity drift")
        cases = []
        for row in report["cases"]:
            values = {report["candidate_sha256"][label]: item for label, item in row["jax"].items()}
            before = values[baseline_sha]["resident_median_seconds"]
            after = values[optimized_sha]["resident_median_seconds"]
            cases.append(
                {
                    "id": row["id"],
                    "fortran_seconds": row["fortran_median_seconds"],
                    "baseline_seconds": before,
                    "optimized_seconds": after,
                    "optimization_ratio": before / after,
                    "optimized_vs_fortran": row["fortran_median_seconds"] / after,
                }
            )
        runs.append(
            {
                "run": index,
                "order": direction,
                "case_geomean_optimization_ratio": statistics.geometric_mean(
                    row["optimization_ratio"] for row in cases
                ),
                "cases": cases,
            }
        )
    overall = [run["case_geomean_optimization_ratio"] for run in runs]
    result = {
        "schema": "atom-ppm-balanced-benchmark-v1",
        "kind": "post-trial timing sensitivity analysis; zero model calls",
        "benchmark_script_sha256": digest(script),
        "wrapper_sha256": digest(__file__),
        "baseline_sha256": baseline_sha,
        "optimized_sha256": optimized_sha,
        "run_order": list(order),
        "case_geomean_optimization_ratio_median": statistics.median(overall),
        "case_geomean_optimization_ratio_range": [min(overall), max(overall)],
        "runs": runs,
        "interpretation": "Ratios above one favor optimized JAX; ratios below one favor baseline. Small CPU tiles and run-to-run variation limit inference. Fortran comparisons use matched resident-input kernel scopes.",
    }
    if not all(math.isfinite(x) and x > 0 for x in overall):
        raise ValueError("Nonpositive or nonfinite timing ratio")
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output / "summary.json"), "runs": len(runs)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
