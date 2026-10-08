"""Render neutral, reproducible tables from integrity-checked analysis JSON."""

import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("one-shot", "single-repair", "self-review", "multi-agent")


def render(reports, output):
    lines = [
        "# Registered translation experiments",
        "",
        "These results test workflow benefits; acceptance alone does not establish specialist superiority.",
        "Numerical cases are checks within a trial, not independent model trials.",
        "",
    ]
    for path in reports:
        data = json.loads(path.read_text())
        lines += [
            f"## {path.stem}",
            "",
            f"Analysis SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`",
            "",
            "| Task | Workflow | Accepted / completed | Calls | Known tokens | Other outcomes |",
            "|---|---|---:|---:|---:|---|",
        ]
        for task in sorted(
            {r["kernel"] for r in data["trials"]},
            key=lambda name: {"fillz": 0, "ppm": 1, "pert_ppm": 2, "fill_gfs": 3, "fv_tp_2d": 4}[
                name
            ],
        ):
            for arm in ARMS:
                rows = [r for r in data["trials"] if r["kernel"] == task and r["condition"] == arm]
                completed = [r for r in rows if r["accepted"] is not None]
                other = (
                    ", ".join(r.get("outcome", "unrun") for r in rows if not r["accepted"])
                    or "None"
                )
                lines.append(
                    f"| {task} | {arm} | {sum(r['accepted'] for r in completed)} / {len(completed)} | {sum(r['consumed_calls'] for r in completed)} | {sum(r['reported_tokens'] for r in completed):,} | {other} |"
                )
        p = data["primary"]
        lines += [
            "",
            f"Matched team versus self-review: {p['team_wins']} wins, {p['team_losses']} losses, {p['ties']} ties in {p['completed_pairs']} completed task/repeat blocks.",
            "",
            data["interpretation"],
            "",
        ]
    lines += [
        "## Interpretation boundaries",
        "",
        "- Report supervision timeouts separately from numerical rejection; retain both in operational completion counts.",
        "- Delayed numerical audits are supplemental and cannot replace registered outcomes.",
        "- Token and call counts describe inference effort. Trial wall time includes supervision and evaluation, not kernel acceleration.",
        "- The specialist arm uses generation/revision plus validation and adversarial review, not every available GEOS role.",
        "- Related FV3 entrypoints do not establish transfer to ECCO, ModelE or LIS.",
        "- One requested model alias is studied; model-independent interfaces do not constitute a cross-model evaluation.",
        "- No full-model science certification, GPU speedup, new physics or state-of-the-art superiority follows from these results.",
        "",
    ]
    output.write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.analysis, args.output)
