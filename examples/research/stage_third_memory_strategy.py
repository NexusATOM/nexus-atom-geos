"""Stage a third experimental strategy from completed remap_2d evidence.

The curator sees only the origin translation, its held-out report, and the
two older lessons. It receives no evaluation-task source or test cases.
"""

import argparse
import asyncio
import hashlib
import json
import shutil
from pathlib import Path

from geos_agents.agents import EvidenceCuratorAgent
from nexus_atom_agents import BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_agents.nooa_codex import TransportNOOAClient
from nexus_atom_geos.evidence_learning import curate_and_stage
from nexus_atom_geos.mapz import fresh_remap


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def main(args):
    registration = json.loads(args.registration.read_text())
    summary = json.loads(args.summary.read_text())
    spec = registration["specification"]
    if (spec["phase"] != 2 or spec["task"] != "remap_2d"
            or summary["registration_sha256"] != registration["sha256"]
            or summary["completed_trials"] != len(spec["trials"])):
        raise ValueError("Origin phase is incomplete or mismatched")
    rows = [r for r in summary["rows"] if r["accepted"]]
    if not rows:
        raise ValueError("No independently accepted remap_2d candidate")
    order = {t["id"]: i for i, t in enumerate(spec["trials"])}
    rows.sort(key=lambda r: (r["condition"] != "memory", order[r["id"]]))
    row = rows[0]
    trial = args.campaign.resolve() / "nooa" / row["id"]
    if digest(trial / "trial.json") != row["trial_summary_sha256"]:
        raise ValueError("Accepted trial digest mismatch")
    experiments = list(trial.glob("component/experiments/*"))
    if len(experiments) != 1:
        raise ValueError("Origin experiment missing or ambiguous")
    origin = experiments[0]
    report = origin / "validation.json"
    candidate = origin / "candidate.py"
    evaluation_manifest = origin / "isolated-evaluation" / "manifest.json"
    if (not report.is_file() or not candidate.is_file() or not evaluation_manifest.is_file()
            or digest(report) != row["evaluations"][-1]["report_sha256"]
            or not json.loads(report.read_text())["passed"]
            or json.loads(evaluation_manifest.read_text()).get("candidate_sha256")
            != digest(candidate)):
        raise ValueError("Origin lacks hash-bound accepted evidence")
    source = fresh_remap.extract("remap_2d").encode()
    if hashlib.sha256(source).hexdigest() != spec["source"]["source_sha256"]:
        raise ValueError("Origin source differs from registration")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = args.output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.f90").write_bytes(source)
    shutil.copyfile(candidate, evidence / "accepted-jax.py")
    shutil.copyfile(report, evidence / "accepted-heldout-report.json")
    shutil.copyfile(args.summary, evidence / "origin-summary.json")
    for index, prior in enumerate(args.prior_lesson, start=1):
        shutil.copyfile(prior, evidence / f"prior-lesson-{index}.json")
    files = {
        "origin_fortran": "origin-source.f90",
        "accepted_jax": "accepted-jax.py",
        "accepted_report": "accepted-heldout-report.json",
        "phase_summary": "origin-summary.json",
        **{f"prior_lesson_{i}": f"prior-lesson-{i}.json" for i in (1, 2)},
    }
    objective = (
        "Derive one narrow, actionable, falsifiable RepositoryAgent translation "
        "strategy from this independently verified GEOS remap_2d translation. "
        "It must differ from both prior staged lessons. Explain its source "
        "evidence, scope of applicability, and when it must not be applied. "
        "Treat previous memory as hypotheses, not proof that it helped. "
        "Cite only supplied evidence IDs. No future evaluation source, test cases, "
        "or outcome is available. Do not quote held-out arrays or assert transfer."
    )
    transport = CodexRuntime(
        args.model, reasoning=args.reasoning, timeout=None, max_calls=1,
        protected_paths=(Path(__file__).resolve().parents[3], args.output.resolve()),
    )
    ledger = CallLedger(args.output / "inference-calls.sqlite", max_calls=1,
                        configuration={"study": "third-memory-strategy",
                                       "origin_source_sha256": spec["source"]["source_sha256"]})
    client = TransportNOOAClient(args.model, directory=args.output / "inference",
                                 transport=BudgetedRuntime(transport, ledger))
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client), evidence, files, args.lessons,
        origin_source_sha256=spec["source"]["source_sha256"],
        lesson_kind="strategy", learning_objective=objective,
    )
    receipt = {
        "schema": "atom-geos-third-memory-curation-v1",
        "origin_trial": row["id"],
        "origin_source_sha256": spec["source"]["source_sha256"],
        "registration_sha256": registration["sha256"],
        "evidence_sha256": {key: digest(evidence / name) for key, name in files.items()},
        "staged_lesson": staged.name, "staged_sha256": digest(staged),
        "model": args.model, "reasoning": args.reasoning,
        "physical_calls": ledger.snapshot(), "reported_tokens": client.tokens,
    }
    (args.lessons / "third-curation-run.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"staged": str(staged), "reported_tokens": client.tokens}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--prior-lesson", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    args = parser.parse_args()
    if len(args.prior_lesson) != 2:
        parser.error("Exactly two earlier lessons are required")
    asyncio.run(main(args))
