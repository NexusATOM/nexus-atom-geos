"""Record why the authored midpoint shortcut cannot become agent guidance.

The two deterministic audits are post-hoc development-set tests. This script
checks their identities against frozen registrations and records rejection;
it does not create a model-generated or preregistered translation outcome.
"""

import argparse
import hashlib
import json
from pathlib import Path

from nexus_atom_geos.research_study import load


def read(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def decide(mappm_audit: Path, map_scalar_audit: Path,
           mappm_registration: Path, map_scalar_registration: Path,
           mappm_private: Path, map_scalar_private: Path) -> dict:
    entries = []
    for name, audit_path, registration_path, private in (
        ("mappm", mappm_audit, mappm_registration, mappm_private),
        ("map_scalar", map_scalar_audit, map_scalar_registration, map_scalar_private),
    ):
        audit, audit_sha = read(audit_path)
        registration, _ = read(registration_path)
        spec = load(registration_path)
        if (
            audit["schema"] != f"atom-geos-{name}-midpoint-audit-v1"
            or audit["model_generated"] is not False
            or audit["registered_trial"] is not False
            or audit["source_sha256"] != spec["task"]["source_sha256"]
            or audit["development_sha256"] != spec["task"]["development_sha256"]
            or audit["passed"] is not False
            or audit["numerical_failure_count"] < 1
            or audit["cases"] != spec["task"]["development_cases"]
        ):
            raise ValueError(f"Unverified or non-rejecting {name} audit")
        for filename, expected in (
            ("source.f90", audit["source_sha256"]),
            ("candidate.py", audit["candidate_sha256"]),
            ("validation.json", audit["validation_sha256"]),
        ):
            if hashlib.sha256((private / filename).read_bytes()).hexdigest() != expected:
                raise ValueError(f"{name} private {filename} differs from the audit")
        report = json.loads((private / "validation.json").read_text())
        if (
            report["passed"] is not False
            or report["cases"] != audit["cases"]
            or len(report["numerical_failures"]) != audit["numerical_failure_count"]
        ):
            raise ValueError(f"{name} private validation contradicts the audit")
        entries.append({
            "task": name,
            "registration_sha256": registration["sha256"],
            "audit_sha256": audit_sha,
            "source_sha256": audit["source_sha256"],
            "candidate_sha256": audit["candidate_sha256"],
            "cases": audit["cases"],
            "numerical_failures": audit["numerical_failure_count"],
            "max_absolute_error": audit["max_absolute_error"],
        })
    if entries[0]["source_sha256"] == entries[1]["source_sha256"]:
        raise ValueError("Rejection requires distinct source routines")
    return {
        "schema": "atom-geos-negative-lesson-rejection-v1",
        "lesson": "Replace partial pressure-layer integration with midpoint lookup",
        "decision": "reject-for-reuse",
        "basis": "Both deterministic development-only implementations disagree with independently compiled Fortran on distinct GEOS routines",
        "scope": "Authored shortcut, not an EvidenceCuratorAgent proposal or model-generated translation",
        "audits": entries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mappm-audit", type=Path, required=True)
    parser.add_argument("--map-scalar-audit", type=Path, required=True)
    parser.add_argument("--mappm-registration", type=Path, required=True)
    parser.add_argument("--map-scalar-registration", type=Path, required=True)
    parser.add_argument("--mappm-private", type=Path, required=True)
    parser.add_argument("--map-scalar-private", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = decide(args.mappm_audit, args.map_scalar_audit,
                    args.mappm_registration, args.map_scalar_registration,
                    args.mappm_private, args.map_scalar_private)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"decision": result["decision"], "tasks": len(result["audits"])}))
