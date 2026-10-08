"""Audit exported comparison trials and summarize all arms without inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from nexus_atom_geos.comparison_study import ARMS
from nexus_atom_geos.ppm.study import fingerprint
from nexus_atom_geos.research_study import load


def analyze(manifest, exports):
    spec = load(manifest)
    rows = []
    for trial in spec["trials"]:
        root = exports / trial["id"]
        path = root / "summary.json"
        if not path.exists():
            rows.append({**trial, "status": "unrun-or-unexported", "accepted": None})
            continue
        summary = json.loads(path.read_text())
        assert summary["registration_sha256"] == fingerprint(spec)
        assert summary["trial"] == trial
        for name, digest in summary["artifact_sha256"].items():
            artifact = (root / name).resolve()
            assert artifact.is_relative_to(root.resolve())
            assert hashlib.sha256(artifact.read_bytes()).hexdigest() == digest
        generated = set()
        for response in (root / "responses").glob("*.txt"):
            data = json.loads(response.read_text())
            if isinstance(data.get("source"), str):
                generated.add(hashlib.sha256(data["source"].encode()).hexdigest())
        for candidate in root.glob("**/candidate.py"):
            assert hashlib.sha256(candidate.read_bytes()).hexdigest() in generated
        if summary["accepted"]:
            report = json.loads((root / "validation.json").read_text())
            assert report["passed"] is True and not report["failed_cases"]
            assert "validation.json" in summary["artifact_sha256"]
            assert report["split"] == "heldout"
            assert report["split_sha256"] == spec["kernels"][trial["kernel"]]["heldout_sha256"]
            assert report["cases"] == spec["kernels"][trial["kernel"]]["heldout_cases"]
        assert summary["consumed_calls"] <= spec["per_trial_limits"]["calls"]
        error = summary.get("error") or ""
        if summary["accepted"]:
            outcome = "accepted"
        elif "inspection was not recorded" in error:
            outcome = "supervision_timeout"
        elif "SandboxExecutionError" in error and summary.get("diagnostic_candidate_frame_present"):
            outcome = "candidate_execution_failure"
        elif summary.get("candidate_status") == "rejected":
            outcome = "heldout_rejection"
        elif "Development validation failed" in error:
            outcome = "development_rejection"
        else:
            outcome = "execution_or_transport_failure"
        rows.append(
            {
                **trial,
                "outcome": outcome,
                **{
                    k: summary.get(k)
                    for k in (
                        "status",
                        "accepted",
                        "error_type",
                        "error",
                        "consumed_calls",
                        "reported_tokens",
                        "calls_with_unknown_usage",
                        "elapsed_seconds_including_inspection",
                    )
                },
            }
        )
    groups = {}
    for arm in ARMS:
        selected = [r for r in rows if r["condition"] == arm]
        done = [r for r in selected if r["accepted"] is not None]
        groups[arm] = dict(
            registered=len(selected),
            completed=len(done),
            accepted=sum(r["accepted"] for r in done),
            outcomes={
                kind: sum(r["outcome"] == kind for r in done)
                for kind in sorted({r["outcome"] for r in done})
            },
            calls=sum(r["consumed_calls"] for r in done),
            known_tokens=sum(r["reported_tokens"] for r in done),
        )
    pairs, wins, losses, ties = 0, 0, 0, 0
    for kernel in spec["kernels"]:
        for repeat in sorted({r["repeat"] for r in rows}):
            block = {
                r["condition"]: r for r in rows if r["kernel"] == kernel and r["repeat"] == repeat
            }
            a, b = block["multi-agent"]["accepted"], block["self-review"]["accepted"]
            if a is None or b is None:
                continue
            pairs += 1
            wins += a and not b
            losses += b and not a
            ties += a == b
    discordant = wins + losses
    pvalue = (
        min(
            1.0,
            2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant,
        )
        if discordant
        else 1.0
    )
    return dict(
        registration_sha256=fingerprint(spec),
        trials=rows,
        groups=groups,
        primary=dict(
            completed_pairs=pairs,
            team_wins=wins,
            team_losses=losses,
            ties=ties,
            exact_discordant_pair_pvalue=pvalue,
        ),
        interpretation="Exploratory related-FV3-task sample. Pairing is by task/repeat, not a shared model seed. Missing trials are excluded explicitly. Completed supervision failures remain in workflow completion counts, separately classified; they are not numerical failures. The exact paired calculation treats blocks as independent and does not establish generalization across GEOS algorithms. No favorable stopping or retrospective trial exclusion.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.manifest, args.exports)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["groups"], indent=2))
