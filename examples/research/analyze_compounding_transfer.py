"""Audit and summarize one frozen accumulated-memory evaluation cohort."""

import argparse
import hashlib
import json
from pathlib import Path

from analyze_learning_transfer import read_trial
from nexus_atom_geos.compounding_transfer import CONDITIONS, TASKS
from nexus_atom_geos.research_study import load


def analyze(spec: dict, private_runs: Path, registration_sha256: str,
            receipts: tuple[Path, ...]) -> dict:
    if spec["schema"] != "atom-geos-compounding-transfer-v1":
        raise ValueError("Unexpected study schema")
    rows = [
        read_trial(private_runs, trial, registration_sha256,
                   spec["tasks"][trial["task"]]["source_sha256"])
        for trial in spec["trials"]
    ]
    expected = {
        "baseline": None,
        "neutral": hashlib.sha256(spec["neutral_guidance"].encode()).hexdigest(),
        **{condition: hashlib.sha256(spec["memory_guidance"][condition].encode()).hexdigest()
           for condition in CONDITIONS if condition.startswith("memory")},
    }
    for row in rows:
        if row["status"] == "unrun":
            continue
        condition = row["condition"]
        expected_status = (
            "experimental-unapproved" if condition.startswith("memory") else
            "neutral-control" if condition == "neutral" else "none"
        )
        if row["binding_status"] != expected_status:
            raise ValueError("Guidance binding status mismatch")
        for handoff in row["agent_handoffs"]:
            wanted = expected[condition] if handoff["capability"] == "translation.generate" else None
            if handoff["guidance_sha256"] != wanted:
                raise ValueError("Guidance reached the wrong role or had wrong bytes")
        if row["accepted"]:
            heldout = [e for e in row["evaluations"] if e["split"] == "heldout"]
            if (len(heldout) != 1 or not heldout[0]["passed"] or
                    heldout[0]["cases"] != spec["tasks"][row["task"]]["heldout_cases"]):
                raise ValueError("Accepted trial lacks registered held-out evidence")
    by_pair = {}
    for row in rows:
        by_pair.setdefault((row["task"], row["repeat"]), {})[row["condition"]] = row
    comparisons = []
    for (task, repeat), arms in sorted(by_pair.items()):
        for prior in ("baseline", "neutral", "memory1", "memory2"):
            expanded, control = arms["memory3"], arms[prior]
            complete = expanded["accepted"] is not None and control["accepted"] is not None
            both = complete and expanded["accepted"] and control["accepted"]
            comparisons.append({
                "task": task, "repeat": repeat, "control": prior,
                "complete": complete,
                "acceptance_delta": (int(expanded["accepted"]) - int(control["accepted"]))
                if complete else None,
                "call_saving_when_both_accepted":
                (control["physical_calls"] - expanded["physical_calls"]) if both else None,
                "token_saving_when_both_accepted":
                (control["reported_tokens"] - expanded["reported_tokens"]) if both else None,
                "iteration_saving_when_both_accepted":
                (control["candidate_iterations"] - expanded["candidate_iterations"])
                if both else None,
            })
    curation = []
    for index, path in enumerate(receipts):
        receipt = json.loads(path.read_text())
        expected_lesson = spec["memory"][index]
        if (receipt["staged_lesson"] != expected_lesson["filename"] or
                receipt["staged_sha256"] != expected_lesson["file_sha256"] or
                receipt["origin_source_sha256"] != expected_lesson["origin_source_sha256"]):
            raise ValueError("Curation receipt does not match frozen lesson")
        curation.append({
            "lesson_id": expected_lesson["id"],
            "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "physical_calls": receipt["physical_calls"]["consumed_calls"],
            "reported_tokens": receipt["reported_tokens"],
        })
    grouped = {
        task: {
            condition: [r for r in rows if r["task"] == task and r["condition"] == condition]
            for condition in CONDITIONS
        }
        for task in TASKS
    }
    return {
        "schema": "atom-geos-compounding-transfer-summary-v1",
        "study_id": spec["study_id"], "registration_sha256": registration_sha256,
        "completed_trials": sum(r["status"] == "terminal" for r in rows),
        "registered_trials": len(rows), "rows": rows,
        "paired_comparisons": comparisons, "curation": curation,
        "task_condition": {
            task: {
                condition: {
                    "completed": sum(r["status"] == "terminal" for r in group),
                    "accepted": sum(r["accepted"] is True for r in group),
                    "physical_calls_when_accepted": sum(r["physical_calls"] for r in group)
                    if all(r["accepted"] is True for r in group) else None,
                    "reported_tokens_when_accepted": sum(r["reported_tokens"] for r in group)
                    if all(r["accepted"] is True for r in group) else None,
                }
                for condition, group in groups.items()
            }
            for task, groups in grouped.items()
        },
        "claim_status": "Incomplete cohort; no learning inference" if any(
            r["status"] != "terminal" for r in rows
        ) else "Complete fresh-run cross-routine cohort; assess task-level and curation-inclusive results before any compounding claim",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-runs", type=Path, required=True)
    parser.add_argument("--curation-receipt", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.curation_receipt) != 3:
        parser.error("Three ordered curation receipts are required")
    spec = load(args.manifest)
    result = analyze(spec, args.private_runs,
                     json.loads(args.manifest.read_text())["sha256"],
                     tuple(args.curation_receipt))
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"completed": result["completed_trials"],
                      "registered": result["registered_trials"]}))
