"""Derive a compact, hash-verified table from a public Fortran-goal trial export."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def verified(root, summary, name):
    path = root / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["artifact_sha256"][name]:
        raise ValueError(f"Artifact hash mismatch: {name}")
    return json.loads(path.read_text())


def summarize(root):
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text())
    baseline = verified(root, summary, "development-profile.json")
    optimized = verified(root, summary, "performance-comparison-1.json")
    optimization = verified(root, summary, "optimization.json")
    development = verified(root, summary, "development-1/validation.json")
    optimized_development = verified(
        root, summary, "optimization-development-1/validation.json"
    )
    heldout = verified(root, summary, "validation.json")
    before = baseline["fortran_jax_comparison"]["blocks"]
    after = optimized["blocks"]
    if len(before) != 4 or len(after) != 4:
        raise ValueError("Expected four paired timing blocks")
    case_ids = sorted(before[0]["jax_speedup_vs_fortran_by_case"])
    if any(set(b["jax_speedup_vs_fortran_by_case"]) != set(case_ids) for b in before + after):
        raise ValueError("Timing blocks disagree on case identities")
    cases = []
    for case_id in case_ids:
        row = {"id": case_id, "primary": case_id.startswith("512x128-")}
        for name, blocks in (("baseline", before), ("optimized", after)):
            ratios = [b["jax_speedup_vs_fortran_by_case"][case_id] for b in blocks]
            row[name] = {
                "ratios_by_block": ratios,
                "median": statistics.median(ratios),
                "minimum": min(ratios),
                "maximum": max(ratios),
            }
        cases.append(row)
    primary = [c for c in cases if c["primary"]]
    if min(c["optimized"]["minimum"] for c in primary) != optimized["speedup"]:
        raise ValueError("Primary minimum does not match promotion evidence")
    return {
        "schema": "atom-ppm-fortran-goal-summary-v1",
        "trial_id": summary["trial"]["id"],
        "registration_sha256": summary["registration_sha256"],
        "accepted": summary["accepted"],
        "physical_inference_calls": summary["consumed_calls"],
        "reported_tokens": summary["reported_tokens"],
        "wall_seconds_including_inspection": summary["elapsed_seconds_including_inspection"],
        "development": {
            "passed": development["passed"],
            "cases": development["cases"],
            "failed_cases": len(development["failed_cases"]),
        },
        "optimized_development": {
            "passed": optimized_development["passed"],
            "cases": optimized_development["cases"],
            "failed_cases": len(optimized_development["failed_cases"]),
        },
        "heldout": {
            "passed": heldout["passed"],
            "cases": heldout["cases"],
            "failed_cases": len(heldout["failed_cases"]),
            "max_absolute_error": heldout["max_absolute_error"],
        },
        "candidate_sha256": {
            "baseline": optimization["baseline_sha256"],
            "optimized": optimization["candidate_sha256"],
        },
        "minimum_primary_speedup": optimized["speedup"],
        "minimum_primary_baseline_speedup": baseline["baseline_target"]["speedup"],
        "minimum_required_speedup": optimization["minimum_speedup"],
        "case_rows": cases,
        "timing_scope": optimized["timing_scope"],
        "limitations": summary["limitations"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = summarize(args.export)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accepted": data["accepted"], "speedup": data["minimum_primary_speedup"]}))
