"""Audit whether saved candidate errors reached agents as useful feedback.

This post-hoc, no-model audit never changes a registered trial outcome. It
publishes only report/source hashes and bounded error text, not candidates or
the private Fortran oracle.
"""

import argparse
import hashlib
import json
from pathlib import Path

from nexus_atom_geos.kernel_evaluation import _candidate_traceback


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(trial: Path) -> dict:
    trial = trial.resolve(strict=True)
    state = json.loads((trial / "trial.json").read_text())
    if state["status"] != "terminal":
        raise ValueError("Only a terminal registered trial may be audited")
    rows = []
    for directory in sorted(trial.glob("component/experiments/*/development-*")):
        report = directory / "validation.json"
        stderr = directory / "isolated-evaluation/candidate.stderr"
        candidate = directory / "isolated-evaluation/candidate-input/candidate.py"
        manifest = directory / "isolated-evaluation/manifest.json"
        if not all(path.is_file() for path in (report, stderr, candidate, manifest)):
            continue
        result = json.loads(report.read_text())
        if result.get("failure_class") != "candidate_execution":
            continue
        record = json.loads(manifest.read_text())
        if record["candidate_sha256"] != sha(candidate):
            raise ValueError("Saved candidate differs from evaluation manifest")
        rows.append({
            "development_attempt": directory.name,
            "candidate_sha256": sha(candidate),
            "validation_sha256": sha(report),
            "stderr_sha256": sha(stderr),
            "old_failed_case": result["failed_cases"][0],
            "actionable_exception": _candidate_traceback(stderr.read_bytes(), candidate),
        })
    return {
        "schema": "atom-geos-candidate-feedback-audit-v1",
        "claim_scope": "post-hoc feedback extraction; registered outcomes unchanged",
        "trial_id": state["trial"]["id"],
        "trial_summary_sha256": sha(trial / "trial.json"),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(audit(args.trial), stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)
