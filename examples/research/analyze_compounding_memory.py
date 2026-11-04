"""Compare two frozen translation phases, including lesson-curation effort."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def analyze(first, second, curation):
    if (first["phase"] != 1 or second["phase"] != 2
            or first["completed_trials"] != first["registered_trials"]
            or second["completed_trials"] != second["registered_trials"]):
        raise ValueError("Both registered phases must be complete")
    results = []
    for phase in (first, second):
        arms = defaultdict(list)
        for row in phase["rows"]:
            if row["status"] != "terminal":
                raise ValueError("Nonterminal trial in completed phase")
            arms[row["condition"]].append(row)
        results.append({
            "phase": phase["phase"], "task": phase["task"],
            "conditions": {
                name: {
                    "accepted": sum(r["accepted"] is True for r in rows),
                    "trials": len(rows),
                    "calls": sum(r["physical_calls"] or 0 for r in rows),
                    "reported_tokens": sum(r["reported_tokens"] or 0 for r in rows),
                    "candidate_iterations": sum(r["candidate_iterations"] or 0 for r in rows),
                }
                for name, rows in sorted(arms.items())
            },
        })
    cur_calls = sum(r["physical_calls"]["consumed_calls"] for r in curation)
    cur_tokens = sum(r["reported_tokens"] for r in curation)
    memory = [r["conditions"]["memory"] for r in results]
    neutral = [r["conditions"]["neutral"] for r in results]
    prior = results[1]["conditions"]["prior"]
    all_accepted = all(
        arm["accepted"] == arm["trials"] for arm in (*memory, *neutral, prior)
    )
    # Savings are positive when memory uses fewer resources. Include curation
    # on the cumulative side; phase-two prior comparison uses only the second
    # lesson's curation cost because the first lesson is shared by both arms.
    return {
        "schema": "atom-geos-compounding-accounting-v1",
        "phases": results,
        "curation": {"calls": cur_calls, "reported_tokens": cur_tokens},
        "all_comparison_arms_accepted": all_accepted,
        "memory_vs_neutral_cumulative_call_saving_after_curation": (
            sum(a["calls"] - b["calls"] for a, b in zip(neutral, memory)) - cur_calls
            if all_accepted else None
        ),
        "memory_vs_neutral_cumulative_token_saving_after_curation": (
            sum(a["reported_tokens"] - b["reported_tokens"]
                for a, b in zip(neutral, memory)) - cur_tokens
            if all_accepted else None
        ),
        "phase2_memory_vs_prior_call_saving_after_new_curation": (
            prior["calls"] - memory[1]["calls"] - curation[1]["physical_calls"]["consumed_calls"]
            if prior["accepted"] == prior["trials"] and memory[1]["accepted"] == memory[1]["trials"]
            else None
        ),
        "phase2_memory_vs_prior_token_saving_after_new_curation": (
            prior["reported_tokens"] - memory[1]["reported_tokens"] - curation[1]["reported_tokens"]
            if prior["accepted"] == prior["trials"] and memory[1]["accepted"] == memory[1]["trials"]
            else None
        ),
        "interpretation_limit": "Two within-GEOS tasks cannot establish compounding improvement",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, required=True)
    parser.add_argument("--phase2", type=Path, required=True)
    parser.add_argument("--curation", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.curation) != 2:
        parser.error("Exactly two curation receipts are required in sequence")
    result = analyze(
        json.loads(args.phase1.read_text()), json.loads(args.phase2.read_text()),
        [json.loads(p.read_text()) for p in args.curation],
    )
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"all_comparison_arms_accepted": result["all_comparison_arms_accepted"],
                      "cumulative_call_saving": result["memory_vs_neutral_cumulative_call_saving_after_curation"]}))
