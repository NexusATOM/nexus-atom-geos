"""Export a public, source-free summary of the registered transfer runs."""

import argparse
import hashlib
import json
from pathlib import Path

from nexus_atom_geos.handoffs import HandoffLog
from nexus_atom_geos.research_study import load


def read_trial(root: Path, trial: dict, registration_sha256: str, source_sha256: str) -> dict:
    path = root / "nooa" / trial["id"]
    row = {**trial, "status": "unrun", "accepted": None}
    summary_path = path / "trial.json"
    if not summary_path.is_file():
        return row
    raw = summary_path.read_bytes()
    summary = json.loads(raw)
    if summary["trial"] != trial or summary["registration_sha256"] != registration_sha256:
        raise ValueError("Trial identity or registration mismatch")
    binding_path = path / "guidance-binding.json"
    if json.loads(binding_path.read_text()) != summary["guidance_binding"]:
        raise ValueError("Guidance binding mismatch")
    physical = summary.get("physical_inference_ledger") or {}
    calls = physical.get("calls", [])
    tokens = 0
    for call in calls:
        usage = call.get("usage")
        if usage:
            tokens += json.loads(usage)["tokens"]
    handoffs = []
    experiment_dirs = list(path.glob("component/experiments/*"))
    for experiment_dir in experiment_dirs:
        source_path = experiment_dir / "source.f90"
        if source_path.is_file() and hashlib.sha256(source_path.read_bytes()).hexdigest() != source_sha256:
            raise ValueError("Trial source differs from registered GEOS source")
    for event_file in path.glob("component/experiments/*/agent-records/handoffs.jsonl"):
        for event in HandoffLog(event_file).verify():
            handoffs.append(
                {
                    "agent": event["agent"],
                    "capability": event["capability"],
                    "guidance_sha256": event.get("role_guidance_sha256"),
                }
            )
    evaluations = []
    for experiment_dir in experiment_dirs:
        for report_path in sorted(experiment_dir.glob("development-*/validation.json")) + [experiment_dir / "validation.json"]:
            if report_path.is_file():
                report = json.loads(report_path.read_text())
                evaluations.append(
                    {
                        "split": report.get("split"),
                        "passed": report.get("passed"),
                        "cases": report.get("cases"),
                        "max_absolute_error": report.get("max_absolute_error"),
                        "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
                    }
                )
    # A generated proposal can fail syntax or safety screening before a
    # development directory exists. Count generation records, not executions.
    candidate_iterations = sum(
        len(list(experiment_dir.glob("agent-*-generate.json")))
        for experiment_dir in experiment_dirs
    )
    row.update(
        status=summary["status"],
        accepted=summary["accepted"] if summary["status"] == "terminal" else None,
        candidate_status=summary.get("candidate_status"),
        execution_status=summary.get("execution_status"),
        failure_class=(summary.get("error") or "").split(":", 1)[0] or None,
        physical_calls=physical.get("consumed_calls"),
        reported_tokens=tokens,
        elapsed_seconds=summary.get("elapsed_seconds_including_inspection"),
        binding_status=summary["guidance_binding"]["status"],
        binding_sha256=hashlib.sha256(binding_path.read_bytes()).hexdigest(),
        trial_summary_sha256=hashlib.sha256(raw).hexdigest(),
        agent_handoffs=handoffs,
        candidate_iterations=candidate_iterations,
        evaluations=evaluations,
    )
    return row


def analyze(spec: dict, root: Path, registration_sha256: str) -> dict:
    rows = [
        read_trial(root, trial, registration_sha256, spec["tasks"][trial["task"]]["source_file_sha256"])
        for trial in spec["trials"]
    ]
    if any(row["condition"] == "strategy" and row.get("binding_status") not in {
        "experimental-unapproved", None
    } for row in rows):
        raise ValueError("A strategy run lacks its experimental binding")
    for row in rows:
        expected = {
            "baseline": None,
            "strategy": spec["strategy_sha256"],
            "neutral": spec["neutral_sha256"],
        }[row["condition"]]
        for handoff in row.get("agent_handoffs", []):
            actual = handoff["guidance_sha256"]
            if actual != (expected if handoff["capability"] == "translation.generate" else None):
                raise ValueError("Guidance reached the wrong role or had the wrong hash")
    grouped = {}
    for row in rows:
        grouped.setdefault((row["task"], row["repeat"]), {})[row["condition"]] = row
    pairs = []
    for (task, repeat), conditions in sorted(grouped.items()):
        baseline = conditions["baseline"]
        for condition in ("strategy", "neutral"):
            guided = conditions[condition]
            complete = baseline["accepted"] is not None and guided["accepted"] is not None
            pairs.append(
                {
                    "task": task,
                    "repeat": repeat,
                    "comparison": condition,
                    "complete": complete,
                    "acceptance_delta": (
                        int(guided["accepted"]) - int(baseline["accepted"])
                        if complete else None
                    ),
                    "call_delta_when_both_accepted": (
                        guided["physical_calls"] - baseline["physical_calls"]
                        if complete and baseline["accepted"] and guided["accepted"]
                        else None
                    ),
                }
            )
    return {
        "schema": "atom-geos-learning-transfer-summary-v1",
        "study_id": spec["study_id"],
        "registration_sha256": registration_sha256,
        "completed_trials": sum(row["status"] == "terminal" for row in rows),
        "registered_trials": len(rows),
        "rows": rows,
        "paired_comparisons": pairs,
        "claim_status": (
            "descriptive-only; all arms complete; compare strategy with neutral before inferring learning"
            if all(row["status"] == "terminal" for row in rows)
            else "descriptive-only; report incomplete arms and do not infer learning from unrun trials"
        ),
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
    with args.output.open("x") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"completed": result["completed_trials"], "registered": result["registered_trials"]}))
