"""Stage a cited, unapproved lesson from completed map_scalar evidence.

The future translation target and both of its evaluation splits are withheld
from the curator. This is proposal generation, not lesson qualification.
"""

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
from nexus_atom_geos.mapz import map_scalar_reference


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(campaign: Path, row: dict) -> Path:
    trial = campaign / "nooa" / row["id"]
    matches = list(trial.glob("component/experiments/*"))
    if len(matches) != 1 or digest(trial / "trial.json") != row["trial_summary_sha256"]:
        raise ValueError(f"Origin trial is missing or differs: {row['id']}")
    if json.loads((trial / "trial.json").read_text())["status"] != "terminal":
        raise ValueError("Origin trial is not terminal")
    return matches[0]


async def main(args) -> None:
    campaign = args.campaign.resolve(strict=True)
    registration = json.loads(args.registration.read_text())
    spec = registration["specification"]
    summary = json.loads(args.summary.read_text())
    if (summary["completed_trials"] != summary["registered_trials"]
            or summary["registration_sha256"] != registration["sha256"]):
        raise ValueError("Origin study is incomplete or mismatched")
    if summary["completed_trials"] != 8:
        raise ValueError("Expected the complete eight-trial origin study")
    source = map_scalar_reference.extract().encode()
    if hashlib.sha256(source).hexdigest() != spec["task"]["source_sha256"]:
        raise ValueError("Origin source mismatch")
    rows = {(row["condition"], row["repeat"]): row for row in summary["rows"]}
    accepted_row = rows["strategy", 1]
    repaired_row = rows["neutral", 2]
    if accepted_row["accepted"] is not True or repaired_row["accepted"] is not True:
        raise ValueError("Expected independently accepted origin trials")
    accepted = experiment(campaign, accepted_row)
    repaired = experiment(campaign, repaired_row)
    accepted_reports = (
        accepted / "development-1" / "validation.json",
        accepted / "validation.json",
    )
    for path, recorded in zip(accepted_reports, accepted_row["evaluations"], strict=True):
        if digest(path) != recorded["report_sha256"] or not json.loads(path.read_text())["passed"]:
            raise ValueError("Accepted candidate lacks verified checks")
    failed_reports = (
        repaired / "development-1" / "validation.json",
        repaired / "development-2" / "validation.json",
    )
    for path, recorded in zip(failed_reports, repaired_row["evaluations"][:2], strict=True):
        if digest(path) != recorded["report_sha256"] or json.loads(path.read_text())["passed"]:
            raise ValueError("Failed candidate evidence mismatch")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.f90").write_bytes(source)
    shutil.copyfile(accepted / "candidate.py", evidence / "accepted-jax.py")
    shutil.copyfile(repaired / "development-1" / "candidate.py",
                    evidence / "runtime-failure-jax.py")
    shutil.copyfile(repaired / "development-2" / "candidate.py",
                    evidence / "precision-failure-jax.py")
    shutil.copyfile(args.summary, evidence / "origin-summary.json")
    shutil.copyfile(args.negative_decision, evidence / "negative-decision.json")
    files = {
        "origin_fortran": "origin-source.f90",
        "accepted_jax": "accepted-jax.py",
        "runtime_failure_jax": "runtime-failure-jax.py",
        "precision_failure_jax": "precision-failure-jax.py",
        "study_summary": "origin-summary.json",
        "negative_lesson_decision": "negative-decision.json",
    }
    objective = (
        "Derive one narrow, actionable, falsifiable translation strategy for "
        "RepositoryAgent from this completed GEOS map_scalar evidence. The "
        "accepted candidate passed separate development and held-out compiled-Fortran "
        "checks; the repaired neutral run first encountered incompatible JAX branch "
        "types, then failed float64 numerical cases before passing. The authored "
        "midpoint shortcut failed independent checks on two GEOS routines. "
        "Explain a source-grounded sequence for dtype-safe array and branch handling, "
        "exact partial-layer integration, and checking scientific invariants. Predict "
        "a failure mode this sequence might prevent on a genuinely different future "
        "routine and conditions where it will not help. Cite only verified evidence IDs. "
        "Do not quote held-out arrays or claim this evidence already proves transfer. "
        "The future target source and cases are not in this packet."
    )
    transport = CodexRuntime(
        args.model, reasoning=args.reasoning, timeout=None, max_calls=1,
        protected_paths=(args.apl_checkout.resolve(strict=True), output, campaign),
    )
    ledger = CallLedger(
        output / "inference-calls.sqlite", max_calls=1,
        configuration={"study": "map-scalar-strategy-curation",
                       "origin_source_sha256": spec["task"]["source_sha256"]},
    )
    client = TransportNOOAClient(
        args.model, directory=output / "inference",
        transport=BudgetedRuntime(transport, ledger),
    )
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client), evidence, files, args.lessons,
        origin_source_sha256=spec["task"]["source_sha256"],
        lesson_kind="strategy", learning_objective=objective,
    )
    receipt = {
        "schema": "atom-geos-map-scalar-strategy-curation-v1",
        "model": args.model, "reasoning": args.reasoning,
        "origin_source_sha256": spec["task"]["source_sha256"],
        "registration_sha256": registration["sha256"],
        "evidence_sha256": {key: digest(evidence / name)
                            for key, name in files.items()},
        "staged_lesson": staged.name,
        "staged_sha256": digest(staged),
        "physical_calls": ledger.snapshot(),
        "reported_tokens": client.tokens,
    }
    (args.lessons / "curation-run.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"staged": str(staged),
                      "reported_tokens": receipt["reported_tokens"]}))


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
