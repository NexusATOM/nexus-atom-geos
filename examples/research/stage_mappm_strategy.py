"""Curate a cited strategy from completed mappm evidence for a future task.

Only completed origin artifacts enter the packet. The future target source,
development cases and held-out cases are not shown to the curator.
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
from nexus_atom_geos.mapz import mappm_reference


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def experiment(campaign: Path, condition: str) -> Path:
    trial = campaign / "nooa" / (
        "geos-mappm-execution-mode-20261103-mappm-" + condition + "-1"
    )
    matches = list(trial.glob("component/experiments/*"))
    if len(matches) != 1 or not (trial / "trial.json").is_file():
        raise ValueError(f"Missing unique completed {condition} experiment")
    if json.loads((trial / "trial.json").read_text())["status"] != "terminal":
        raise ValueError("Origin trial is not terminal")
    return matches[0]


async def main(args) -> None:
    campaign = args.campaign.resolve(strict=True)
    registration = json.loads(args.registration.read_text())
    spec = registration["specification"]
    summary = json.loads(args.summary.read_text())
    if (summary["completed_trials"] != 8 or summary["registered_trials"] != 8
            or summary["registration_sha256"] != registration["sha256"]):
        raise ValueError("Origin study is incomplete or mismatched")
    source = mappm_reference.extract().encode()
    if hashlib.sha256(source).hexdigest() != spec["task"]["source_sha256"]:
        raise ValueError("Origin source mismatch")
    neutral = experiment(campaign, "neutral")
    guided = experiment(campaign, "strategy")
    for report in (neutral / "development-1" / "validation.json",
                   neutral / "validation.json"):
        if not json.loads(report.read_text())["passed"]:
            raise ValueError("Accepted candidate lacks both passing checks")
    repair_audit = json.loads(args.repair_audit.read_text())
    failed_candidate = guided / "development-1" / "candidate.py"
    if digest(failed_candidate) != repair_audit["rows"][0]["candidate_sha256"]:
        raise ValueError("Failed candidate differs from feedback audit")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.f90").write_bytes(source)
    shutil.copyfile(neutral / "candidate.py", evidence / "accepted-jax.py")
    shutil.copyfile(failed_candidate, evidence / "failed-jax.py")
    shutil.copyfile(args.summary, evidence / "origin-summary.json")
    shutil.copyfile(args.repair_audit, evidence / "repair-feedback-audit.json")
    shutil.copyfile(args.midpoint_audit, evidence / "midpoint-audit.json")
    files = {
        "origin_fortran": "origin-source.f90",
        "accepted_jax": "accepted-jax.py",
        "failed_jax": "failed-jax.py",
        "study_summary": "origin-summary.json",
        "repair_feedback": "repair-feedback-audit.json",
        "bad_shortcut": "midpoint-audit.json",
    }
    objective = (
        "Derive one narrow, actionable, falsifiable translation strategy for "
        "RepositoryAgent from this completed GEOS mappm comparison. The "
        "independently checked accepted JAX candidate passed both development "
        "and held-out Fortran comparisons; the failed candidate raised a JAX "
        "TracerArrayConversionError, and the deterministic midpoint shortcut "
        "failed development checks. Explain a concrete sequence for handling "
        "array inputs at the JAX boundary, source branch and overlap semantics, "
        "and validation of compiled execution. Predict when the sequence might "
        "reduce failed candidates on a distinct future routine and when it "
        "will not. Cite only verified evidence IDs. Do not quote held-out "
        "arrays or propose giving them to the generator. This lesson remains "
        "staged and unapproved until matched prospective replay; do not claim "
        "the observed trial proves transfer."
    )
    transport = CodexRuntime(
        args.model, reasoning=args.reasoning, timeout=None, max_calls=1,
        protected_paths=(args.apl_checkout.resolve(strict=True), output, campaign),
    )
    ledger = CallLedger(
        output / "inference-calls.sqlite", max_calls=1,
        configuration={"study": "mappm-strategy-curation",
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
        "schema": "atom-geos-mappm-strategy-curation-v1",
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
    parser.add_argument("--repair-audit", type=Path, required=True)
    parser.add_argument("--midpoint-audit", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    asyncio.run(main(parser.parse_args()))
