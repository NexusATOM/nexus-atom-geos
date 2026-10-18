"""Export selected trial evidence without copying private APL code or oracle arrays.

Review the export before publication. Requests/candidates/reviews remain exact
bytes; local-path-bearing text fails export rather than being silently redacted.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

from nexus_atom_geos.handoffs import HandoffLog


def public_diagnostic(error):
    """Redact local paths in diagnostic metadata, never candidate/response bytes."""
    if not isinstance(error, str):
        return error
    return re.sub(r"/(?:Users|private/tmp|var/folders)/[^\s\"']+", "[local-path]", error)


def export_trial(root, output):
    root, output = Path(root), Path(output)
    trial = json.loads((root / "trial.json").read_text())
    if trial["status"] not in {"terminal", "driver_failed"}:
        raise ValueError("Trial must be terminal before export")
    experiments = list((root / "component/experiments").glob("*"))
    if len(experiments) != 1:
        raise ValueError("Expected exactly one trial experiment")
    experiment = experiments[0]
    selected = {}
    if (root / "source-semantics.json").is_file():
        selected["source-semantics.json"] = root / "source-semantics.json"
    if (root / "protocol-note.json").is_file():
        selected["protocol-note.json"] = root / "protocol-note.json"
    for name in (
        "candidate.py",
        "validation.json",
        "agentic-history.json",
        "split-manifest.json",
        "pre-optimization-candidate.py",
        "optimization.json",
        "development-profile.json",
        "performance-comparison.json",
    ):
        path = experiment / name
        if path.is_file():
            selected[name] = path
    for path in experiment.glob("agent-*.json"):
        selected[path.name] = path
    handoffs = experiment / "agent-records/handoffs.jsonl"
    if handoffs.is_file():
        HandoffLog(handoffs).verify()
        selected["agent-records/handoffs.jsonl"] = handoffs
    for directory in experiment.glob("development-*"):
        for name in ("candidate.py", "validation.json", "inspection.json"):
            path = directory / name
            if path.is_file():
                selected[f"{directory.name}/{name}"] = path
    for directory in sorted(experiment.glob("optimization-development*")):
        if directory.is_dir():
            for name in ("candidate.py", "validation.json", "inspection.json"):
                path = directory / name
                if path.is_file():
                    selected[f"{directory.name}/{name}"] = path
    for path in sorted(experiment.glob("performance-comparison*/pair-*/summary.json")):
        selected[str(path.relative_to(experiment))] = path
    for path in sorted(experiment.glob("performance-comparison-*.json")):
        selected[path.name] = path
    curation = trial.get("curation")
    public_curation = None
    if isinstance(curation, dict) and curation.get("status") == "staged_unapproved":
        lesson = Path(curation["lesson"]).resolve(strict=True)
        if lesson.parent != (root / "lessons").resolve(strict=True):
            raise ValueError("Staged lesson is outside the trial lessons directory")
        record = json.loads(lesson.read_text())
        digest = hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        if lesson.name != f"{digest}.staged.json":
            raise ValueError("Staged lesson hash mismatch")
        selected["curation/staged-lesson.json"] = lesson
        public_curation = {
            "status": "staged_unapproved",
            "evidence_ids": sorted(curation["evidence_ids"]),
            "lesson_sha256": digest,
        }
    inference = []
    observed = {}
    directories = list((experiment / "agent-records").glob("codex-*"))
    directories.extend((root / "inference").glob("codex-*"))
    for directory in sorted(directories):
        receipt = json.loads((directory / "receipt.json").read_text())
        role = (
            receipt["task_id"].split(".", 1)[1]
            if "." in receipt["task_id"]
            else f"inference-{receipt['call_number']:03d}"
        )
        if f"requests/{role}.json" in selected:
            raise ValueError("Duplicate inference evidence identity")
        selected[f"requests/{role}.json"] = directory / "request.json"
        inference.append(
            {
                key: receipt.get(key)
                for key in (
                    "task_id",
                    "status",
                    "requested_model",
                    "returned_model",
                    "reasoning",
                    "billing",
                    "cost_usd",
                    "request_sha256",
                    "usage",
                    "wall_seconds",
                    "isolation_verified",
                    "isolation_mode",
                    "isolation_profile_sha256",
                    "cli_version",
                    "token_limit_enforced",
                    "response_contract",
                    "response_schema_sha256",
                )
            }
        )
        # Recover observational usage even when application-envelope parsing failed.
        # This does not change the failed receipt or refund its call reservation.
        events_path = directory / "events.jsonl"
        events = (
            [json.loads(line) for line in events_path.read_text().splitlines()]
            if events_path.exists()
            else []
        )
        completions = [event["usage"] for event in events if event.get("type") == "turn.completed"]
        finals = [
            event["item"]["text"]
            for event in events
            if event.get("type") == "item.completed"
            and event.get("item", {}).get("type") == "agent_message"
        ]
        usage = completions[0] if len(completions) == 1 else None
        if usage is not None and any(
            type(usage.get(key)) is not int or usage[key] < 0
            for key in ("input_tokens", "output_tokens")
        ):
            raise ValueError("Invalid observed usage")
        inference[-1]["observed_completion_usage"] = usage
        inference[-1]["observed_usage_source"] = "saved turn.completed event" if usage else None
        if finals:
            # Preserve every message if progress prose preceded the payload.
            # Export is observational: it never changes a failed runtime outcome.
            if len(finals) > 1:
                for index, message in enumerate(finals, 1):
                    observed[f"messages/{role}-{index:03d}.txt"] = message.encode()
            try:
                final_object = json.loads(finals[-1])
            except json.JSONDecodeError:
                final_object = None
            if len(finals) == 1 or isinstance(final_object, dict):
                observed[f"responses/{role}.txt"] = finals[-1].encode()
    data = {name: source.read_bytes() for name, source in selected.items()}
    data.update(observed)
    # These are user/environment paths, not numerical evidence. Fail before writes.
    for name, content in data.items():
        if any(marker in content for marker in (b"/Users/", b"/private/tmp/", b"/var/folders/")):
            raise ValueError(f"Review local-path-bearing evidence before export: {name}")
    summary = {
        key: trial.get(key)
        for key in (
            "trial",
            "registration_sha256",
            "candidate_runtime",
            "coordinator_runtime",
            "status",
            "accepted",
            "candidate_status",
            "execution_status",
            "error_type",
            "error",
            "apl_revision",
            "elapsed_seconds_including_inspection",
            "intervention",
        )
    }
    if isinstance(summary.get("error"), str):
        raw_error = summary["error"]
        summary["diagnostic_candidate_frame_present"] = bool(
            re.search(r'File "[^"\n]*/candidate\.py", line', raw_error)
        )
        summary["error"] = public_diagnostic(raw_error)
        if summary["error"] != raw_error:
            summary["private_error_sha256"] = hashlib.sha256(raw_error.encode()).hexdigest()
            summary["diagnostic_redaction"] = (
                "Local paths redacted in error metadata only; original private trial unchanged"
            )
    summary["environment"] = {
        key: value
        for key, value in trial.get("environment", {}).items()
        if key != "protected_paths"
    }
    summary["inference"] = inference
    summary["curation"] = public_curation
    physical = trial.get("physical_inference_ledger")
    summary["consumed_calls"] = (physical or trial["ledger"])["consumed_calls"]
    if physical is not None:
        summary["logical_agent_calls"] = trial["ledger"]["consumed_calls"]
        summary["call_accounting"] = (
            "physical inference reservations including parsing failures; logical agent steps recorded separately"
        )
    summary["reported_tokens"] = sum(
        r["observed_completion_usage"]["input_tokens"]
        + r["observed_completion_usage"]["output_tokens"]
        for r in inference
        if r.get("observed_completion_usage")
    )
    summary["calls_with_unknown_usage"] = summary["consumed_calls"] - sum(
        bool(r.get("observed_completion_usage")) for r in inference
    )
    summary["dollar_cost"] = None
    summary["artifact_sha256"] = {
        name: hashlib.sha256(content).hexdigest() for name, content in data.items()
    }
    if "optimization.json" in data:
        optimization = json.loads(data["optimization.json"])
        summary["optimization"] = {
            key: optimization.get(key)
            for key in (
                "status",
                "baseline_sha256",
                "candidate_sha256",
                "development_passed",
                "minimum_speedup",
                "speedup",
                "comparable",
                "max_optimization_attempts",
                "attempts",
            )
        }
        summary["performance_target_met"] = optimization.get("status") == "performance_accepted"
        measured_attempts = [
            item["speedup"]
            for item in optimization.get("attempts", [])
            if type(item.get("speedup")) in (int, float) and item.get("comparable") is True
        ]
        if measured_attempts:
            summary["best_measured_speedup"] = max(measured_attempts)
        summary["numerical_accepted"] = summary.get("candidate_status") == "validated"
        summary["accepted_scope"] = (
            "combined numerical and measured performance goal"
            if optimization.get("max_optimization_attempts") is not None
            else "historical numerical translation; performance target reported separately"
        )
    summary["limitations"] = [
        "Each export is one registered trial; study-level comparisons require all registered outcomes and an explicit analysis",
        "Scripted APL coordinator; candidate runtime separately identified",
        "Inspection intervention retained; no unattended-execution claim",
        "macOS hard RAM bound unverified; protected paths cover known copies only",
        "Requested model alias is not an immutable returned model identifier",
        "Subscription dollar cost unknown; generic ledger cost is not billing evidence",
        "Trial time includes inspection and evaluation, not a kernel speedup measurement",
    ]
    if trial.get("candidate_runtime") == "nooa":
        summary["limitations"][0] = (
            "Registered FV3 study; interpret using its declared task scope and all outcomes, without GEOS-wide or cross-model superiority claims"
        )
    if "performance-comparison.json" in data:
        summary["limitations"][-1] = (
            "Performance evidence is warm, synchronized resident-input JAX CPU timing "
            "on small independent tiles, not full GEOS or GPU acceleration"
        )
    output.mkdir(parents=True, exist_ok=False)
    for name, content in data.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = export_trial(args.trial_root, args.output)
    print(
        json.dumps(
            {
                "trial": summary["trial"],
                "accepted": summary["accepted"],
                "consumed_calls": summary["consumed_calls"],
            }
        )
    )
