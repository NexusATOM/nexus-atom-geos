"""Stage the first sequential-memory lesson from completed mapn_tracer evidence."""

import argparse
import asyncio
import hashlib
import json
import shutil
from pathlib import Path

from nexus_atom_agents import BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_agents.nooa_codex import TransportNOOAClient

from geos_agents.agents import EvidenceCuratorAgent
from nexus_atom_geos.evidence_learning import curate_and_stage
from nexus_atom_geos.mapz import mapn_tracer_reference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(campaign, row):
    trial = campaign / "nooa" / row["id"]
    matches = list(trial.glob("component/experiments/*"))
    if len(matches) != 1 or digest(trial / "trial.json") != row["trial_summary_sha256"]:
        raise ValueError("Origin trial is missing or differs")
    if json.loads((trial / "trial.json").read_text())["status"] != "terminal":
        raise ValueError("Origin trial is not terminal")
    return matches[0]


async def main(args):
    summary = json.loads(args.summary.read_text())
    registration = json.loads(args.registration.read_text())
    spec = registration["specification"]
    if (summary["completed_trials"] != summary["registered_trials"]
            or summary["completed_trials"] != 12
            or summary["registration_sha256"] != registration["sha256"]):
        raise ValueError("Origin study is incomplete or mismatched")
    source = mapn_tracer_reference.extract().encode()
    if hashlib.sha256(source).hexdigest() != spec["task"]["source_sha256"]:
        raise ValueError("Pinned origin source changed")
    rows = {(r["condition"], r["repeat"]): r for r in summary["rows"]}
    accepted_row, repaired_row = rows["strategy", 1], rows["baseline", 3]
    if not accepted_row["accepted"] or not repaired_row["accepted"]:
        raise ValueError("Selected origin results are not independently accepted")
    accepted = experiment(args.campaign.resolve(), accepted_row)
    repaired = experiment(args.campaign.resolve(), repaired_row)
    for root, row in ((accepted, accepted_row), (repaired, repaired_row)):
        report = root / "validation.json"
        if (digest(report) != row["evaluations"][-1]["report_sha256"]
                or not json.loads(report.read_text())["passed"]):
            raise ValueError("Origin held-out validation mismatch")
    failed = repaired / "development-1" / "validation.json"
    if (digest(failed) != repaired_row["evaluations"][0]["report_sha256"]
            or json.loads(failed.read_text())["passed"]):
        raise ValueError("Expected a verified failed candidate")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = args.output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.f90").write_bytes(source)
    shutil.copyfile(accepted / "candidate.py", evidence / "accepted-jax.py")
    shutil.copyfile(repaired / "development-1" / "candidate.py", evidence / "failed-jax.py")
    shutil.copyfile(failed, evidence / "failed-development.json")
    shutil.copyfile(args.summary, evidence / "origin-summary.json")
    shutil.copyfile(args.negative_decision, evidence / "negative-decision.json")
    files = {
        "origin_fortran": "origin-source.f90",
        "accepted_jax": "accepted-jax.py",
        "failed_jax": "failed-jax.py",
        "failed_development": "failed-development.json",
        "study_summary": "origin-summary.json",
        "negative_decision": "negative-decision.json",
    }
    objective = (
        "Derive one narrow, actionable, falsifiable translation strategy for "
        "RepositoryAgent from this completed GEOS multi-tracer remapping evidence. "
        "Explain what source-grounded procedure could prevent a failure on a "
        "different future remapping routine, and where that procedure would not "
        "apply. The accepted candidate passed compiled-Fortran and physical "
        "checks. The failed first development candidate and negative-control "
        "decision are evidence, not authority. Cite only packet evidence IDs. "
        "Do not quote held-out arrays or claim transfer is proved. The future "
        "target source and cases are not supplied."
    )
    transport = CodexRuntime(
        args.model, reasoning=args.reasoning, timeout=None, max_calls=1,
        protected_paths=(args.apl_checkout.resolve(), args.campaign.resolve(),
                         args.output.resolve(), Path(__file__).resolve().parents[2]),
    )
    ledger = CallLedger(
        args.output / "inference-calls.sqlite", max_calls=1,
        configuration={"study": "sequential-memory-first-lesson",
                       "origin_source_sha256": spec["task"]["source_sha256"]},
    )
    client = TransportNOOAClient(
        args.model, directory=args.output / "inference",
        transport=BudgetedRuntime(transport, ledger),
    )
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client), evidence, files, args.lessons,
        origin_source_sha256=spec["task"]["source_sha256"],
        lesson_kind="strategy", learning_objective=objective,
    )
    receipt = {
        "schema": "atom-geos-sequential-memory-curation-v1",
        "model": args.model, "reasoning": args.reasoning,
        "origin_source_sha256": spec["task"]["source_sha256"],
        "registration_sha256": registration["sha256"],
        "evidence_sha256": {key: digest(evidence / name) for key, name in files.items()},
        "staged_lesson": staged.name, "staged_sha256": digest(staged),
        "physical_calls": ledger.snapshot(), "reported_tokens": client.tokens,
    }
    (args.lessons / "curation-run.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"staged": str(staged), "reported_tokens": client.tokens}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--negative-decision", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    asyncio.run(main(parser.parse_args()))
