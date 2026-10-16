"""Replay every first proposal/revision pair in the extension's review arms.

Post-hoc deterministic audit, zero inference calls, no modification of registered
outcomes. Both versions are inspected and sandboxed; failures remain failures.
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_geos.complexity.reference import verified_source
from nexus_atom_geos.complexity.study import IsolatedComplexityModel
from nexus_atom_geos.research_study import load


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


async def inspect(candidate, inspection_dir):
    sha = digest(candidate.read_text())
    inspection_dir.mkdir(parents=True, exist_ok=True)
    pending = inspection_dir / (sha + ".pending.json")
    pending.write_text(json.dumps(dict(candidate=str(candidate), sha256=sha)))
    approval = inspection_dir / (sha + ".review.json")
    deadline = time.monotonic() + 600
    while not approval.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("Audit inspection not recorded")
        await asyncio.sleep(0.5)
    record = json.loads(approval.read_text())
    if (
        record.get("sha256") != sha
        or record.get("decision") != "execute"
        or not record.get("notes")
        or not record.get("reviewer")
    ):
        raise ValueError("Invalid explicit source inspection")
    if digest(candidate.read_text()) != sha:
        raise ValueError("Candidate changed after inspection")
    return record


async def main(args):
    spec = load(args.manifest)
    selected = [t for t in spec["trials"] if t["condition"] in ("multi-agent", "self-review")]
    args.output.mkdir(parents=True, exist_ok=False)
    plan = dict(
        kind="post-hoc review-effect audit",
        registered_study=spec["study_id"],
        trials=[t["id"] for t in selected],
        selection="Every self-review and specialist-team trial, first candidate round only; no outcome-based selection",
        comparison="Exact generated source before review versus exact revised source after review, before numerical feedback",
        live_model_calls=0,
        scope="Descriptive paired audit; does not replace registered outcomes or prove general role superiority",
    )
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2))
    base = Path(sys.base_prefix)
    results = []
    for trial in selected:
        public = args.exports / trial["id"]
        summary = json.loads((public / "summary.json").read_text())
        assert summary["trial"] == trial
        generation = json.loads((public / "agent-1-generate.json").read_text())["proposal"][
            "source"
        ]
        raw_generation = json.loads((public / "responses/inference-001.txt").read_text())["source"]
        assert generation == raw_generation
        revised = (public / "development-1/candidate.py").read_text()
        assert digest(revised) == summary["artifact_sha256"]["development-1/candidate.py"]
        root = args.output / trial["id"]
        root.mkdir()
        manifest = dict(
            trial=trial,
            before_sha256=digest(generation),
            after_sha256=digest(revised),
            live_model_calls=0,
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
        model = IsolatedComplexityModel(
            trial["kernel"],
            python=base / "Resources/Python.app/Contents/MacOS/Python",
            python_base=base,
            site_packages=args.site_packages,
        )
        result = dict(manifest=manifest, versions={})
        for label, source in [("before_review", generation), ("after_review", revised)]:
            directory = root / label
            directory.mkdir()
            candidate = directory / "candidate.py"
            candidate.write_text(source)
            inspection = await inspect(candidate, args.inspection_dir)
            reports = {}
            for split in ("development", "heldout"):
                target = directory / split
                target.mkdir()
                (target / "candidate.py").write_text(source)
                (target / "source.f90").write_text(verified_source(trial["kernel"]))
                evaluate = model.validate_development if split == "development" else model.validate
                try:
                    report = await evaluate(
                        target, 300, SimpleNamespace(output_name="candidate.py")
                    )
                except Exception as exc:
                    report = dict(
                        passed=False,
                        evaluation_failed=True,
                        error_type=type(exc).__name__,
                        private_error_sha256=digest(str(exc)),
                    )
                reports[split] = report
                print(trial["id"], label, split, report["passed"], flush=True)
            result["versions"][label] = dict(inspection=inspection, reports=reports)
        (root / "audit.json").write_text(json.dumps(result, indent=2))
        results.append(
            dict(
                trial=trial["id"],
                before=all(
                    r["passed"] for r in result["versions"]["before_review"]["reports"].values()
                ),
                after=all(
                    r["passed"] for r in result["versions"]["after_review"]["reports"].values()
                ),
            )
        )
    (args.output / "summary.json").write_text(
        json.dumps(dict(plan=plan, results=results), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "exports", "output", "inspection-dir", "site-packages"):
        parser.add_argument("--" + name, type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
