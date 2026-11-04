"""Stage a second memory lesson only after all remap_z trials are terminal."""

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
from nexus_atom_geos.mapz import fresh_remap


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def main(args):
    registration = json.loads(args.registration.read_text())
    summary = json.loads(args.summary.read_text())
    spec = registration["specification"]
    if (spec["phase"] != 1 or spec["task"] != "remap_z"
            or summary["registration_sha256"] != registration["sha256"]
            or summary["completed_trials"] != summary["registered_trials"]
            or summary["registered_trials"] != len(spec["trials"])):
        raise ValueError("Origin phase is incomplete or mismatched")
    accepted_rows = [r for r in summary["rows"] if r["accepted"]]
    if not accepted_rows:
        raise ValueError("No independently accepted phase-one candidate; do not curate")
    # Predeclared preference: an accepted memory arm, otherwise first accepted
    # control in randomized registration order. Do not choose by target outcome.
    order = {t["id"]: i for i, t in enumerate(spec["trials"])}
    accepted_rows.sort(key=lambda r: (r["condition"] != "memory", order[r["id"]]))
    row = accepted_rows[0]
    trial = args.campaign.resolve() / "nooa" / row["id"]
    if digest(trial / "trial.json") != row["trial_summary_sha256"]:
        raise ValueError("Accepted trial digest mismatch")
    matches = list(trial.glob("component/experiments/*"))
    if len(matches) != 1:
        raise ValueError("Origin experiment missing or ambiguous")
    origin = matches[0]
    report = origin / "validation.json"
    if (not report.is_file() or digest(report) != row["evaluations"][-1]["report_sha256"]
            or not json.loads(report.read_text())["passed"]):
        raise ValueError("Accepted origin lacks verified held-out report")
    candidate = origin / "candidate.py"
    evaluation_manifest = origin / "isolated-evaluation" / "manifest.json"
    if (not candidate.is_file() or not evaluation_manifest.is_file()
            or json.loads(evaluation_manifest.read_text()).get("candidate_sha256")
            != digest(candidate)):
        raise ValueError("Accepted source does not match the evaluated candidate")
    source = fresh_remap.extract("remap_z").encode()
    if hashlib.sha256(source).hexdigest() != spec["source"]["source_sha256"]:
        raise ValueError("Origin Fortran extract differs")
    args.output.mkdir(parents=True, exist_ok=False)
    evidence = args.output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.f90").write_bytes(source)
    shutil.copyfile(candidate, evidence / "accepted-jax.py")
    shutil.copyfile(report, evidence / "accepted-heldout-report.json")
    shutil.copyfile(args.summary, evidence / "origin-summary.json")
    shutil.copyfile(args.prior_lesson, evidence / "prior-staged-lesson.json")
    files = {
        "origin_fortran": "origin-source.f90",
        "accepted_jax": "accepted-jax.py",
        "accepted_report": "accepted-heldout-report.json",
        "phase_summary": "origin-summary.json",
        "prior_lesson": "prior-staged-lesson.json",
    }
    objective = (
        "From this completed, independently verified GEOS remap_z translation, "
        "derive one narrow, actionable, falsifiable strategy for RepositoryAgent "
        "that is distinct from the prior staged lesson. Check the source's "
        "descending coordinate convention, boundary comparisons, reconstruction "
        "and numerical execution behavior. Cite only supplied evidence IDs. "
        "State applicability and failure conditions. Do not infer that the "
        "first lesson helped merely because a candidate passed. Do not quote "
        "held-out arrays or claim transfer is proved. No future target source "
        "or development/held-out cases are supplied."
    )
    transport = CodexRuntime(
        args.model, reasoning=args.reasoning, timeout=None, max_calls=1,
        protected_paths=(Path(__file__).resolve().parents[3], args.output.resolve()),
    )
    ledger = CallLedger(args.output / "inference-calls.sqlite", max_calls=1,
                        configuration={"study": "sequential-memory-second-lesson",
                                       "origin_source_sha256": spec["source"]["source_sha256"]})
    client = TransportNOOAClient(args.model, directory=args.output / "inference",
                                 transport=BudgetedRuntime(transport, ledger))
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client), evidence, files, args.lessons,
        origin_source_sha256=spec["source"]["source_sha256"],
        lesson_kind="strategy", learning_objective=objective,
    )
    receipt = {
        "schema": "atom-geos-sequential-memory-curation-v1",
        "origin_trial": row["id"], "origin_source_sha256": spec["source"]["source_sha256"],
        "registration_sha256": registration["sha256"],
        "evidence_sha256": {key: digest(evidence / name) for key, name in files.items()},
        "staged_lesson": staged.name, "staged_sha256": digest(staged),
        "model": args.model, "reasoning": args.reasoning,
        "physical_calls": ledger.snapshot(), "reported_tokens": client.tokens,
    }
    (args.lessons / "phase2-curation-run.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"staged": str(staged), "reported_tokens": client.tokens}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--prior-lesson", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lessons", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    asyncio.run(main(parser.parse_args()))
