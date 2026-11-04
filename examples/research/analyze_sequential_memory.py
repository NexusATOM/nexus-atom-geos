"""Export source-free, hash-checked outcomes of one frozen memory phase."""

import argparse
import hashlib
import json
from pathlib import Path

from analyze_learning_transfer import read_trial
from nexus_atom_geos.research_study import load


def analyze(spec, root, registration_sha256):
    rows = [read_trial(root, trial, registration_sha256,
                       spec["source"]["source_sha256"]) for trial in spec["trials"]]
    expected = {
        "baseline": None,
        "neutral": hashlib.sha256(spec["neutral_guidance"].encode()).hexdigest(),
        "memory": hashlib.sha256(spec["memory_guidance"].encode()).hexdigest(),
    }
    if spec["phase"] == 2:
        expected["prior"] = hashlib.sha256(spec["prior_guidance"].encode()).hexdigest()
    binding_status = {
        "baseline": "none", "neutral": "neutral-control",
        "memory": "experimental-unapproved", "prior": "experimental-prior-snapshot",
    }
    for row in rows:
        if row["status"] == "unrun":
            continue
        if row["binding_status"] != binding_status[row["condition"]]:
            raise ValueError("Trial guidance binding differs from registered condition")
        for handoff in row["agent_handoffs"]:
            wanted = expected[row["condition"]] if handoff["capability"] == "translation.generate" else None
            if handoff["guidance_sha256"] != wanted:
                raise ValueError("Guidance was delivered to the wrong role or with wrong bytes")
        if row["accepted"]:
            final = [e for e in row["evaluations"] if e["split"] == "heldout"]
            if len(final) != 1 or not final[0]["passed"] or final[0]["cases"] != spec["source"]["heldout_cases"]:
                raise ValueError("Accepted trial lacks registered held-out evidence")
    grouped = {}
    for row in rows:
        grouped.setdefault(row["repeat"], {})[row["condition"]] = row
    comparisons = []
    for repeat, arms in sorted(grouped.items()):
        for control in (("baseline", "neutral") if spec["phase"] == 1 else
                        ("baseline", "neutral", "prior")):
            memory, other = arms["memory"], arms[control]
            both = memory["accepted"] is True and other["accepted"] is True
            comparisons.append({
                "repeat": repeat, "control": control,
                "complete": memory["accepted"] is not None and other["accepted"] is not None,
                "acceptance_delta": int(memory["accepted"]) - int(other["accepted"])
                if memory["accepted"] is not None and other["accepted"] is not None else None,
                "call_delta_when_both_accepted": memory["physical_calls"] - other["physical_calls"]
                if both else None,
                "token_delta_when_both_accepted": memory["reported_tokens"] - other["reported_tokens"]
                if both else None,
                "iteration_delta_when_both_accepted": memory["candidate_iterations"] - other["candidate_iterations"]
                if both else None,
            })
    return {
        "schema": "atom-geos-sequential-memory-summary-v1",
        "study_id": spec["study_id"], "phase": spec["phase"], "task": spec["task"],
        "registration_sha256": registration_sha256,
        "completed_trials": sum(r["status"] == "terminal" for r in rows),
        "registered_trials": len(rows), "rows": rows,
        "paired_comparisons": comparisons,
        "claim_status": "feasibility pilot; no compounding claim from one or two targets",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load(args.manifest)
    result = analyze(spec, args.private_runs,
                     json.loads(args.manifest.read_text())["sha256"])
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"completed": result["completed_trials"],
                      "registered": result["registered_trials"]}))
