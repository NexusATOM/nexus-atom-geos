"""Summarize every registered trial from hash-checked public evidence exports."""

import argparse
import hashlib
import json
from pathlib import Path


def rows(manifest, evidence):
    envelope = json.loads(Path(manifest).read_text())
    spec = envelope["specification"]
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != envelope["sha256"]:
        raise ValueError("Registration hash mismatch")
    published = {}
    for path in Path(evidence).glob("*/summary.json"):
        summary = json.loads(path.read_text())
        trial_id = summary["trial"]["id"]
        if trial_id in published or summary["registration_sha256"] != envelope["sha256"]:
            raise ValueError("Duplicate or mismatched trial export")
        for name, digest in summary["artifact_sha256"].items():
            artifact = (path.parent / name).resolve()
            if (
                not artifact.is_relative_to(path.parent.resolve())
                or hashlib.sha256(artifact.read_bytes()).hexdigest() != digest
            ):
                raise ValueError("Evidence artifact hash/path mismatch")
        published[trial_id] = (summary, path.parent)
    if set(published) - {trial["id"] for trial in spec["trials"]}:
        raise ValueError("Export does not belong to this registration")
    output = []
    for trial in spec["trials"]:
        row = {
            "kernel": trial["kernel"],
            "condition": trial["condition"],
            "outcome": "no exported result",
            "calls": None,
            "tokens": None,
            "heldout_cases_passed": None,
        }
        if trial["id"] in published:
            summary, directory = published[trial["id"]]
            inference = summary["inference"]
            tokens = summary.get("reported_tokens")
            if isinstance(inference, dict):  # First live export's original layout.
                tokens = inference["usage"]["input_tokens"] + inference["usage"]["output_tokens"]
            row.update(
                outcome="accepted" if summary["accepted"] else "failed/rejected",
                calls=summary["consumed_calls"],
                tokens=tokens,
            )
            if summary["accepted"]:
                name = (
                    "heldout.json"
                    if "heldout.json" in summary["artifact_sha256"]
                    else "validation.json"
                )
                if name not in summary["artifact_sha256"]:
                    raise ValueError("Accepted export has no hashed held-out report")
                report = json.loads((directory / name).read_text())
                kernel = spec["kernels"][trial["kernel"]]
                if (
                    report.get("passed") is not True
                    or report.get("split") != "heldout"
                    or report.get("split_sha256") != kernel["heldout_sha256"]
                    or report.get("cases") != kernel["heldout_cases"]
                ):
                    raise ValueError("Accepted export lacks matching held-out evidence")
                row["heldout_cases_passed"] = report["cases"]
        output.append(row)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    table = rows(args.manifest, args.evidence)
    print(
        "| Kernel | Condition | Exported outcome | Calls | Reported tokens | Held-out checks passed |"
    )
    print("| --- | --- | --- | ---: | ---: | ---: |")
    for row in table:
        print(
            "| " + " | ".join("—" if value is None else str(value) for value in row.values()) + " |"
        )
