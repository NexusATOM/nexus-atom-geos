"""Ask the NOOA curator for one source-cited strategy from finished PPM evidence.

This uses the subscription-backed Codex transport with a one-call ledger and no
API fallback. The result remains staged and unapproved. It is an experimental
intervention, not a validated learning result.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from nexus_atom_agents import BudgetedRuntime, CallLedger, CodexRuntime
from nexus_atom_agents.nooa_codex import TransportNOOAClient

from geos_agents.agents import EvidenceCuratorAgent
from nexus_atom_geos.evidence_learning import curate_and_stage
from nexus_atom_geos.ppm.reference import verified_source

EVIDENCE = {
    "first_development_validation": "development-1/validation.json",
    "adversarial_review": "agent-1-adversarial.json",
    "final_numerical_validation": "validation.json",
    "optimization_record": "optimization.json",
}


async def main(args):
    root = args.artifacts.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    origin = hashlib.sha256(verified_source().encode()).hexdigest()
    transport = CodexRuntime(
        args.model,
        reasoning=args.reasoning,
        timeout=args.timeout,
        max_calls=1,
        protected_paths=(args.apl_checkout.resolve(), output, root),
    )
    ledger = CallLedger(
        output / "inference-calls.sqlite",
        max_calls=1,
        configuration={"study": "transfer-strategy-curation", "model": args.model, "origin": origin},
    )
    client = TransportNOOAClient(
        args.model,
        directory=output / "inference",
        transport=BudgetedRuntime(transport, ledger),
    )
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client),
        root,
        EVIDENCE,
        output / "lessons",
        origin_source_sha256=origin,
        lesson_kind="strategy",
        learning_objective=(
            "Propose one bounded, reusable translation STRATEGY for the generate role, "
            "learned only from the supplied completed PPM evidence. It must describe "
            "a sequence of source-analysis and implementation decisions that might "
            "transfer to a different GEOS routine with sequential numerical updates. "
            "Do not merely restate the PPM precision rule, a PPM formula, or a past "
            "candidate. State the scope, failure modes, and what evidence is merely "
            "hypothetical. The proposal remains unapproved until "
            "a separate prospective replay demonstrates transfer."
        ),
    )
    record = {
        "schema": "atom-geos-strategy-curation-v1",
        "model": args.model,
        "reasoning": args.reasoning,
        "origin_source_sha256": origin,
        "staged_lesson": str(staged.relative_to(output)),
        "staged_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
        "physical_calls": ledger.snapshot(),
        "reported_tokens": client.tokens,
    }
    (output / "curation-run.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({"staged": str(staged), "reported_tokens": client.tokens}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--timeout", type=float, default=300)
    asyncio.run(main(parser.parse_args()))
