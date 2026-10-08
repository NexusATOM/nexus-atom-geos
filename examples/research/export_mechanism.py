"""Allowlisted export and descriptive analysis of the registered mechanism pilot.

Raw APL source, oracle arrays, execution logs and local paths are never exported.
Exact prompts, model responses and candidate source are preserved byte-for-byte.
"""

import argparse
import hashlib
import json
from pathlib import Path

from export_trial import export_trial

from nexus_atom_geos.ppm.study import fingerprint
from nexus_atom_geos.research_study import load


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root, output):
    trial = read(root / "trial.json")
    experiments = list((root / "component/experiments").glob("*"))
    if len(experiments) != 1:
        raise ValueError("One experiment required")
    experiment = experiments[0]
    selected = {}
    for name in ("evidence-history.json", "inspection.json"):
        if (experiment / name).is_file():
            selected[name] = experiment / name
    for path in experiment.glob("action-*.json"):
        selected[path.name] = path
    for directory in [experiment / "initial", *experiment.glob("step-*")]:
        for name in (
            "candidate.py",
            "evidence.json",
            "smoke.json",
            "probes.json",
            "inspection.json",
        ):
            if (directory / name).is_file():
                selected[f"{directory.name}/{name}"] = directory / name
    data = {name: path.read_bytes() for name, path in selected.items()}
    for name, content in data.items():
        if any(marker in content for marker in (b"/Users/", b"/private/tmp/", b"/var/folders/")):
            raise ValueError("Local paths in exact evidence: " + name)
    summary = export_trial(root, output)
    for name, content in data.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        summary["artifact_sha256"][name] = hashlib.sha256(content).hexdigest()
    summary.update(
        candidate_origin=trial["candidate_origin"],
        live_model_result=trial["live_model_result"],
        elapsed_seconds_including_inspection=trial["elapsed_seconds"],
        consumed_calls=trial["physical_ledger"]["consumed_calls"],
        logical_actions=trial["ledger"]["consumed_calls"],
    )
    summary["calls_with_unknown_usage"] = summary["consumed_calls"] - sum(
        bool(r.get("observed_completion_usage")) for r in summary["inference"]
    )
    summary["limitations"][0] = (
        "Shared-proposal seeded-defect/retention pilot, not a new translation or independent model replication"
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def analyze(manifest, exports):
    spec = load(manifest)
    rows = []
    for trial in spec["trials"]:
        root = exports / trial["id"]
        if not (root / "summary.json").is_file():
            rows.append(dict(**trial, status="unrun-or-unexported", accepted=None))
            continue
        summary = read(root / "summary.json")
        assert summary["trial"] == trial and summary["registration_sha256"] == fingerprint(spec)
        for relative, sha in summary["artifact_sha256"].items():
            path = (root / relative).resolve()
            assert path.is_relative_to(root.resolve()) and digest(path) == sha
        origin_sha = spec["cases"][trial["case"]]["sha256"]
        generated = {origin_sha}
        for response in (root / "responses").glob("*.txt"):
            value = read(response)
            if isinstance(value.get("source"), str):
                generated.add(hashlib.sha256(value["source"].encode()).hexdigest())
        for candidate in root.glob("**/candidate.py"):
            assert digest(candidate) in generated
        history_path = root / "evidence-history.json"
        history = read(history_path) if history_path.is_file() else []
        if summary["accepted"]:
            final = read(root / "validation.json")
            assert final["passed"] and not final["failed_cases"]
            assert final["split_sha256"] == spec["final_split_sha256"]
            assert final["cases"] == 128 and len(history) == 4
        assert summary["consumed_calls"] <= 4
        probe_actions = [h for h in history if h["evidence"]["probes"] is not None]
        rows.append(
            dict(
                **trial,
                status=summary["status"],
                accepted=summary["accepted"],
                origin=summary["candidate_origin"],
                calls=summary["consumed_calls"],
                tokens=summary["reported_tokens"],
                unknown_usage=summary["calls_with_unknown_usage"],
                error=summary.get("error"),
                failure_category=(
                    "accepted"
                    if summary["accepted"]
                    else "probe_contract"
                    if "Courant magnitude" in (summary.get("error") or "")
                    else "proposal_contract"
                    if "complete candidate" in (summary.get("error") or "")
                    else "transport_contract"
                    if "Expected one final response" in (summary.get("error") or "")
                    else "other_failure"
                ),
                probes_requested_in_completed_actions=sum(
                    len(h["requested_probes"]) for h in history
                ),
                distinct_failing_probes=len(
                    {
                        identity
                        for h in probe_actions
                        for identity in h["evidence"]["probes"].get("failed_cases", [])
                    }
                ),
                failing_probe_actions=sum(
                    not h["evidence"]["probes"]["passed"] for h in probe_actions
                ),
                revisions=sum(
                    h["evidence"]["candidate_sha256"]
                    != (
                        origin_sha
                        if i == 0 or trial["arm"] == "independent"
                        else history[i - 1]["evidence"]["candidate_sha256"]
                    )
                    for i, h in enumerate(history)
                ),
                final_candidate_sha256=digest(root / "candidate.py")
                if (root / "candidate.py").is_file()
                else None,
                elapsed_seconds=summary["elapsed_seconds_including_inspection"],
            )
        )
    return dict(
        registration_sha256=fingerprint(spec),
        trials=rows,
        completed=sum(r["accepted"] is not None for r in rows),
        accepted=sum(r["accepted"] is True for r in rows),
        interpretation="One control and one known authored mutation, four workflow configurations each; common tools and call ceilings, different token use. No pooled inference with fresh translation, superiority test or generalization claim.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private-root", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    args = parser.parse_args()
    args.exports.mkdir(parents=True, exist_ok=True)
    for trial in load(args.manifest)["trials"]:
        root, out = args.private_root / "live" / trial["id"], args.exports / trial["id"]
        if out.exists() or not (root / "trial.json").exists():
            continue
        if read(root / "trial.json")["status"] not in ("terminal", "driver_failed"):
            continue
        export(root, out)
    analysis = analyze(args.manifest, args.exports)
    (args.exports / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(json.dumps(analysis, indent=2))
