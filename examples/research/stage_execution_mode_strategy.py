"""Ask the EvidenceCuratorAgent to stage an unapproved execution-mode strategy.

The evidence is a completed, source-preserving post-hoc diagnostic. Staging
does not approve or qualify the proposed guidance for operational use.
"""

import argparse
import asyncio
import hashlib
import json
import shutil
from pathlib import Path

from nexus_atom_agents import BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_agents.nooa_codex import TransportNOOAClient
from run_scalar_execution_mode_diagnostic import saved_candidate

from geos_agents.agents import EvidenceCuratorAgent
from geos_agents.models import LearningProposal
from nexus_atom_geos.evidence_learning import (
    curate_and_stage,
    normalize_verified_citations,
    stage_lesson,
    verified_packet,
)
from nexus_atom_geos.mapz import scalar_reference


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


async def main(args):
    campaign = args.campaign.resolve(strict=True)
    diagnostic = args.diagnostic.resolve(strict=True)
    summary = json.loads(diagnostic.read_text())
    if summary.get("schema") != "atom-geos-scalar-execution-mode-diagnostic-v1":
        raise ValueError("Expected the completed execution-mode diagnostic")
    source = scalar_reference.extract().encode()
    if digest(source) != summary["source_sha256"]:
        raise ValueError("Diagnostic source differs from pinned source")
    trial_spec = json.loads(args.registration.read_text())["specification"]
    if summary["registration_sha256"] != json.loads(args.registration.read_text())["sha256"]:
        raise ValueError("Diagnostic registration differs from frozen study")
    matrix = args.matrix.resolve(strict=True)
    for row in summary["results"]:
        report = matrix / f"{row['origin']}-{row['mode']}-{row['split']}" / "evaluation.json"
        if digest(report.read_bytes()) != row["evaluation_sha256"]:
            raise ValueError(f"Diagnostic report mismatch: {report}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.F90").write_bytes(source)
    shutil.copyfile(diagnostic, evidence / "execution-mode-diagnostic.json")
    files = {
        "origin_fortran": "origin-source.F90",
        "mode_diagnostic": "execution-mode-diagnostic.json",
    }
    for condition in ("baseline", "strategy"):
        candidate, candidate_sha = saved_candidate(campaign, trial_spec["study_id"], condition)
        expected = {
            row["original_candidate_sha256"]
            for row in summary["results"] if row["origin"] == condition
        }
        if expected != {candidate_sha}:
            raise ValueError(f"Diagnostic candidate mismatch: {condition}")
        name = f"{condition}-candidate.py"
        (evidence / name).write_text(candidate)
        files[f"{condition}_candidate"] = name

    objective = (
            "Propose one narrow, falsifiable, reusable translation strategy for "
            "the generate role, based only on the supplied completed GEOS "
            "scalar_profile diagnostic. The exact same saved source can pass "
            "independent compiled-Fortran checks in eager JAX and fail in JIT "
            "execution on step cases; a different saved source shows the "
            "reverse mode intervention. Give an actionable sequence to inspect "
            "source branch thresholds and arithmetic, implement JAX, and validate "
            "the intended compiled execution path before claiming correctness "
            "or speed. Do not recommend simply disabling JIT as a final "
            "performance solution. Predict how this guidance could reduce failed "
            "candidates or calls on a distinct future translation, and state "
            "where it may not apply. The exact compiler cause is unknown, and "
            "this is post-hoc evidence, not proof of transfer. The generating "
            "agent can run development examples, but must never see or run "
            "held-out cases; the independent evaluator handles those. This lesson "
            "must remain staged and unapproved until prospective matched tests."
    )
    if args.recover_result:
        # A prior NOOA call can succeed while local staging rejects a SHA-256
        # citation. Reuse the unchanged typed response instead of paying for
        # another inference call; verify that its request listed these hashes.
        result_path = args.recover_result.resolve(strict=True)
        receipt = json.loads((result_path.parent / "receipt.json").read_text())
        request = (result_path.parent / "request.json").read_text()
        if receipt["status"] != "completed" or any(
            digest((evidence / name).read_bytes()) not in request for name in files.values()
        ):
            raise ValueError("Recovered NOOA result lacks verified request evidence")
        raw = json.loads(result_path.read_text())
        packet = verified_packet(evidence, files)
        proposal = normalize_verified_citations(
            LearningProposal.model_validate(raw["proposal"]), packet
        )
        staged = stage_lesson(
            output / "lessons", proposal, packet,
            origin_source_sha256=digest(source), lesson_kind="strategy",
        )
        provenance = {
            "recovered_result_sha256": digest(result_path.read_bytes()),
            "recovered_receipt_sha256": digest(
                (result_path.parent / "receipt.json").read_bytes()
            ),
            "reported_tokens": raw["usage"]["tokens"],
            "physical_calls": 1,
        }
    else:
        transport = CodexRuntime(
            args.model, reasoning=args.reasoning, timeout=None, max_calls=1,
            protected_paths=(args.apl_checkout.resolve(strict=True), output, campaign),
        )
        ledger = CallLedger(
            output / "inference-calls.sqlite", max_calls=1,
            configuration={"study": "execution-mode-strategy-curation",
                           "origin_source_sha256": digest(source)},
        )
        client = TransportNOOAClient(
            args.model, directory=output / "inference",
            transport=BudgetedRuntime(transport, ledger),
        )
        staged = await curate_and_stage(
            EvidenceCuratorAgent(llm=client), evidence, files, output / "lessons",
            origin_source_sha256=digest(source), lesson_kind="strategy",
            learning_objective=objective,
        )
        provenance = {
            "physical_calls": ledger.snapshot(), "reported_tokens": client.tokens,
        }
    receipt = {
        "schema": "atom-geos-execution-mode-curation-v1",
        "model": args.model, "reasoning": args.reasoning,
        "origin_source_sha256": digest(source),
        "evidence_sha256": {key: digest((evidence / name).read_bytes())
                            for key, name in files.items()},
        "staged_lesson": str(staged.relative_to(output)),
        "staged_sha256": digest(staged.read_bytes()),
        **provenance,
    }
    (output / "curation-run.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"staged": str(staged),
                      "reported_tokens": provenance["reported_tokens"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--diagnostic", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--recover-result", type=Path)
    asyncio.run(main(parser.parse_args()))
