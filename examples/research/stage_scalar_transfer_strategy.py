"""Curate a narrow, unapproved strategy from completed cs_profile evidence."""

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
from nexus_atom_geos.mapz import reference


def _single(root: Path, pattern: str) -> Path:
    matches = list(root.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one completed evidence file for {pattern}, found {len(matches)}")
    return matches[0]


async def main(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evidence = output / "evidence"
    evidence.mkdir()
    (evidence / "origin-source.F90").write_text(reference.extract("cs_profile"))
    files = {"origin_fortran": "origin-source.F90"}
    for condition, root in (("baseline", args.baseline), ("neutral", args.neutral)):
        root = root.resolve(strict=True)
        for kind, pattern in (
            ("candidate", "component/experiments/*/development-1/candidate.py"),
            ("validation", "component/experiments/*/development-1/validation.json"),
        ):
            name = f"{condition}-{kind}.{'py' if kind == 'candidate' else 'json'}"
            shutil.copyfile(_single(root, pattern), evidence / name)
            files[f"{condition}_{kind}"] = name
    origin = hashlib.sha256((evidence / "origin-source.F90").read_bytes()).hexdigest()
    transport = CodexRuntime(
        args.model, reasoning=args.reasoning, timeout=args.timeout, max_calls=1,
        protected_paths=(args.apl_checkout.resolve(), output,
                         args.baseline.resolve(), args.neutral.resolve()),
    )
    ledger = CallLedger(
        output / "inference-calls.sqlite", max_calls=1,
        configuration={"study": "scalar-transfer-strategy-curation", "origin": origin},
    )
    client = TransportNOOAClient(
        args.model, directory=output / "inference",
        transport=BudgetedRuntime(transport, ledger),
    )
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client), evidence, files, output / "lessons",
        origin_source_sha256=origin, lesson_kind="strategy",
        learning_objective=(
            "Propose one narrow, falsifiable translation strategy for the generate role "
            "from this completed GEOS vertical reconstruction evidence. The baseline "
            "candidate failed two float64 order-10 step cases despite repeated repair; "
            "a neutral-prompt candidate passed the same independent compiled-Fortran "
            "checks. Inspect source and candidate code to identify a concrete source "
            "operation-order, predicate, or limiter-branch risk that could transfer "
            "to a different routine. Give a short executable analysis sequence that "
            "a future agent can follow before writing JAX. State an explicit prediction "
            "about fewer failed candidates or calls on unseen tasks, and the scope "
            "where it may not apply. Do not assert a causal mechanism unless the "
            "provided evidence proves it. This is unapproved experimental guidance."
        ),
    )
    (output / "curation-run.json").write_text(json.dumps({
        "schema": "atom-geos-scalar-strategy-curation-v1",
        "model": args.model, "reasoning": args.reasoning,
        "origin_source_sha256": origin,
        "evidence_sha256": {key: hashlib.sha256((evidence / name).read_bytes()).hexdigest()
                            for key, name in files.items()},
        "staged_lesson": str(staged.relative_to(output)),
        "staged_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
        "physical_calls": ledger.snapshot(), "reported_tokens": client.tokens,
    }, indent=2))
    print(json.dumps({"staged": str(staged), "reported_tokens": client.tokens}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--neutral", type=Path, required=True)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-sol")
    parser.add_argument("--reasoning", default="medium")
    parser.add_argument("--timeout", type=float, default=600)
    asyncio.run(main(parser.parse_args()))
