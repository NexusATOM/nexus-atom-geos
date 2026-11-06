"""Validate private matched Explore execution trials and export safe summary."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(manifest: Path, private: Path, receipts: Path, output: Path) -> dict:
    registration = json.loads(manifest.read_text())
    if registration["schema"] != "atom-geos-explore-setup-study-v1":
        raise ValueError("Unknown registration schema")
    rows = []
    for trial_id in registration["trials_in_execution_order"]:
        arm = trial_id.split("-")[-1]
        private_record = private / trial_id / "arm.json"
        record = json.loads(private_record.read_text())
        if record["trial_id"] != trial_id or record["arm"] != arm:
            raise ValueError(f"Arm identity mismatch: {trial_id}")
        if len(record["attempts"]) != record["model_calls"] or len(record["attempts"]) > 2:
            raise ValueError(f"Call/attempt mismatch: {trial_id}")
        if not record["passed"] or not record["attempts"][-1]["execution"]["passed"]:
            raise ValueError(f"Unaccepted trial: {trial_id}")
        receipt_path = receipts / f"{trial_id}.json"
        receipt = json.loads(receipt_path.read_text())
        check = receipt["evaluation"]
        if (receipt["task"] != "copy_corners"
                or receipt["candidate_sha256"] != registration["candidate_sha256"]
                or check["cases"] != 24 or not check["passed"]
                or check["numerical_failures"] or check["physics_failures"]):
            raise ValueError(f"Held-out evaluation mismatch: {trial_id}")
        attempts = []
        for attempt in record["attempts"]:
            choice = attempt["choice"]["interpreter"]
            execution = attempt["execution"]
            if choice not in {"module_python", "system_python"}:
                raise ValueError("Unknown interpreter")
            failure = None
            if not execution["passed"]:
                if "ImportError: libffi.so.8" not in execution["stderr_tail"]:
                    raise ValueError(f"Unexpected failure class: {trial_id}")
                failure = "module-python-libffi-import"
            attempts.append({
                "interpreter": choice, "passed": execution["passed"],
                "failure_class": failure,
                "elapsed_seconds": execution["elapsed_seconds"],
            })
        rows.append({
            "trial_id": trial_id, "arm": arm, "accepted": True,
            "model_calls": record["model_calls"],
            "reported_tokens": record["reported_tokens"],
            "attempts": attempts,
            "max_absolute_error": check["max_absolute_error"],
            "receipt_sha256": sha256(receipt_path),
            "private_arm_sha256": sha256(private_record),
        })
    aggregates = {}
    for arm in ("baseline", "neutral", "guided"):
        subset = [r for r in rows if r["arm"] == arm]
        aggregates[arm] = {
            "trials": len(subset), "accepted": sum(r["accepted"] for r in subset),
            "model_calls": sum(r["model_calls"] for r in subset),
            "reported_tokens": sum(r["reported_tokens"] for r in subset),
            "failed_environment_attempts": sum(
                a["failure_class"] is not None for r in subset for a in r["attempts"]
            ),
        }
    summary = {
        "schema": "atom-geos-explore-setup-summary-v1",
        "registration_sha256": sha256(manifest),
        "claim_scope": "Fixed-code execution lesson across GEOS routines on one Explore image; no fresh translation or full-model validation",
        "rows": rows, "aggregates": aggregates,
        "excluded_preliminary_triplet": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = export(args.manifest, args.private, args.receipts, args.output)
    print(json.dumps(report["aggregates"], indent=2))
