"""Export only completed review-audit evidence; exclude private oracle trees."""

import argparse
import hashlib
import json
from pathlib import Path


def export(source, output):
    summary = json.loads((source / "summary.json").read_text())
    trials = summary["plan"]["trials"]
    assert {r["trial"] for r in summary["results"]} == set(trials)
    files = {"plan.json": source / "plan.json", "summary.json": source / "summary.json"}
    lines = [
        "# Paired review-effect audit",
        "",
        "All six reviewed complexity-extension trials are included. These are post-hoc,",
        "zero-inference replays of the exact first generated proposal and its first revision.",
        "Both development and held-out splits are evaluated; registered outcomes are unchanged.",
        "",
        "| Trial | Before review | After review |",
        "|---|---|---|",
    ]
    for row in summary["results"]:
        name = row["trial"]
        assert Path(name).name == name
        root = source / name
        audit = json.loads((root / "audit.json").read_text())
        assert audit["manifest"]["trial"]["id"] == name
        for version, hash_key in (
            ("before_review", "before_sha256"),
            ("after_review", "after_sha256"),
        ):
            candidate = root / version / "candidate.py"
            assert hashlib.sha256(candidate.read_bytes()).hexdigest() == audit["manifest"][hash_key]
            passed = all(r["passed"] for r in audit["versions"][version]["reports"].values())
            assert passed == row["before" if version == "before_review" else "after"]
            files[f"{name}/{version}/candidate.py"] = candidate
        for filename in ("manifest.json", "audit.json"):
            files[f"{name}/{filename}"] = root / filename
        lines.append(
            f"| {name} | {'Pass' if row['before'] else 'Fail'} | {'Pass' if row['after'] else 'Fail'} |"
        )
    lines += [
        "",
        "Pass means both frozen splits passed. Evaluation exceptions remain failures in the",
        "machine-readable records and must not be described as numerical discrepancies.",
        "A paired improvement identifies a useful revision in this sample; it does not",
        "establish that specialist roles caused a population-level advantage. Unchanged",
        "acceptance can coexist with source changes. No new model calls or candidate edits occurred.",
        "",
        "Exact before/after sources, inspections, split hashes and reports are included.",
        "Private oracle arrays and orchestration source are excluded.",
        "",
    ]
    output.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        target = output / name
        assert not target.exists(), f"Refusing to overwrite {target}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    (output / "README.md").write_text("\n".join(lines))
    hashes = {
        str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "sha256.json"
    }
    (output / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
