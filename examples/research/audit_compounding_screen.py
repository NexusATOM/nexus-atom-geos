"""Export a source-free audit of pre-validation failures in a frozen cohort."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from nexus_atom_geos.research_study import load


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(spec: dict, registration_sha256: str, root: Path) -> dict:
    rows = []
    for trial in spec["trials"]:
        path = root / "nooa" / trial["id"] / "trial.json"
        record = json.loads(path.read_text())
        if (record["trial"] != trial or record["registration_sha256"]
                != registration_sha256 or record["status"] != "terminal"):
            raise ValueError("Nonterminal or registration-mismatched trial")
        if record["accepted"]:
            continue
        inspection = root / "inspections" / trial["id"]
        reviews = list(inspection.glob("*.review.json"))
        if len(reviews) == 1:
            review_path = reviews[0]
            review = json.loads(review_path.read_text())
            candidate_hash = review_path.name.removesuffix(".review.json")
            pending_path = inspection / f"{candidate_hash}.pending.json"
            pending = json.loads(pending_path.read_text())
            candidate = Path(pending["candidate"]).resolve(strict=True)
            if (review["sha256"] != candidate_hash or pending["sha256"] != candidate_hash
                    or digest(candidate) != candidate_hash
                    or not candidate.is_relative_to((root / "nooa" / trial["id"]).resolve())
                    or review["decision"] != "reject"):
                raise ValueError("Safety review is not bound to the generated candidate")
            reason = review["notes"]
            evidence_sha256 = digest(review_path)
        elif not reviews and (record.get("error") or "").startswith("GenerationError:"):
            reason = "structured output failure"
            evidence_sha256 = digest(path)
        else:
            raise ValueError("Non-accepted trial lacks a single classified pre-validation failure")
        rows.append({"trial": trial["id"], "task": trial["task"],
                     "condition": trial["condition"], "repeat": trial["repeat"],
                     "reason": reason, "evidence_sha256": evidence_sha256})
    return {
        "schema": "atom-geos-compounding-screen-audit-v1",
        "study_id": spec["study_id"],
        "registration_sha256": registration_sha256,
        "nonaccepted_trials": len(rows),
        "reason_counts": dict(sorted(Counter(row["reason"] for row in rows).items())),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = load(args.manifest)
    result = audit(spec, json.loads(args.manifest.read_text())["sha256"],
                   args.private_runs)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["reason_counts"]))
