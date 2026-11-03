"""Export a source-free, hash-checked summary of the vertical transfer study."""

import argparse
import json
from pathlib import Path

from analyze_learning_transfer import read_trial

from nexus_atom_geos.research_study import load


def analyze(spec: dict, root: Path, registration_sha256: str) -> dict:
    rows = [
        read_trial(root, t, registration_sha256, spec["tasks"][t["task"]]["source_sha256"])
        for t in spec["trials"]
    ]
    expected_hashes = {
        "baseline": None,
        "strategy": spec["strategy_sha256"],
        "neutral": spec["neutral_sha256"],
        "negative": spec["negative_sha256"],
    }
    for row in rows:
        if row["condition"] == "strategy" and row.get("binding_status") not in {
            "experimental-unapproved", None,
        }:
            raise ValueError("Strategy run lacks experimental binding")
        for handoff in row.get("agent_handoffs", []):
            expected = (
                expected_hashes[row["condition"]]
                if handoff["capability"] == "translation.generate" else None
            )
            if handoff["guidance_sha256"] != expected:
                raise ValueError("Role guidance reached the wrong agent or had the wrong hash")
    grouped = {}
    for row in rows:
        grouped.setdefault((row["task"], row["repeat"]), {})[row["condition"]] = row
    comparisons = []
    for (task, repeat), arms in sorted(grouped.items()):
        baseline = arms["baseline"]
        for condition in ("strategy", "neutral", "negative"):
            other = arms[condition]
            complete = baseline["accepted"] is not None and other["accepted"] is not None
            both_accepted = complete and baseline["accepted"] and other["accepted"]
            comparisons.append({
                "task": task, "repeat": repeat, "comparison": condition,
                "complete": complete,
                "acceptance_delta": int(other["accepted"]) - int(baseline["accepted"])
                if complete else None,
                "call_delta_when_both_accepted": other["physical_calls"] - baseline["physical_calls"]
                if both_accepted else None,
                "token_delta_when_both_accepted": other["reported_tokens"] - baseline["reported_tokens"]
                if both_accepted else None,
                "iteration_delta_when_both_accepted": other["candidate_iterations"] - baseline["candidate_iterations"]
                if both_accepted else None,
            })
    return {
        "schema": "atom-geos-mapz-learning-summary-v1",
        "study_id": spec["study_id"],
        "registration_sha256": registration_sha256,
        "completed_trials": sum(r["status"] == "terminal" for r in rows),
        "registered_trials": len(rows),
        "rows": rows,
        "paired_comparisons": comparisons,
        "claim_status": "descriptive only; strategy must exceed neutral and baseline under matched acceptance",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load(args.manifest)
    registration_sha256 = json.loads(args.manifest.read_text())["sha256"]
    result = analyze(spec, args.private_runs, registration_sha256)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"completed": result["completed_trials"],
                      "registered": result["registered_trials"]}))
