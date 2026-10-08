"""Offline APL/repair/split-evaluation demonstration using scripted source proposals.

The second proposal is the reviewed port. This is NOT model-generated evidence.
Output contains private APL code and oracle data; never publish the directory.
"""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from nexus_atom_agents import AgentResult, BudgetedRuntime, CallLedger
from nexus_atom_translation import Source, TranslationRequest
from nexus_atom_translation.agentic import AgenticTranslationBackend

from nexus_atom_geos.ppm.reference import DATA, REVISION
from nexus_atom_geos.ppm.study import IsolatedPPMStudyModel, frozen_splits


class ReviewedFixture:
    def __init__(self):
        from nexus_atom_geos.ppm import kernel

        self.reviewed_source = Path(kernel.__file__).read_text()

    async def execute(self, task, context, capabilities):
        attempt, role = task.id.split(".")[-2:]
        if role in {"specialist", "adversarial"}:
            proposal = {
                "review": "Scripted fixture review, not model reasoning. Recheck numerical fidelity."
            }
        else:
            proposal = {
                "source": self.reviewed_source
                if attempt == "2"
                else "import jax.numpy as jnp\ndef checked_compute(q,c,spacing,**kw): return jnp.zeros_like(c)"
            }
        return AgentResult(
            proposal=proposal,
            rationale="Offline scripted candidate fixture",
            runtime="reviewed-fixture",
        )


async def main(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dev, held = frozen_splits(pilot=True)
    python_base = Path(sys.base_prefix)
    model = IsolatedPPMStudyModel(
        dev,
        held,
        python=python_base / "Resources/Python.app/Contents/MacOS/Python",
        python_base=python_base,
        site_packages=args.site_packages,
    )
    reviewers = tuple(args.reviewers)
    max_calls = 2 * (1 + len(reviewers) + bool(reviewers))
    ledger = CallLedger(
        output / "calls.sqlite",
        max_calls=max_calls,
        configuration={"runtime": "reviewed-fixture", "reviewers": reviewers},
    )
    backend = AgenticTranslationBackend(
        "jax-ppm-scripted-agentic",
        BudgetedRuntime(ReviewedFixture(), ledger),
        interface="checked_compute(q,c,spacing,*,axis,order,nested,grid_type,lim_fac): JAX array shaped as c",
        reviewers=reviewers,
        max_candidates=2,
    )
    source = DATA / "tp_core.F90"
    request = TranslationRequest(
        request_id="ppm-scripted-repair",
        idempotency_key="ppm-scripted-repair-v1",
        apl_run_id="offline-apl",
        model=model.name,
        backend=backend.name,
        validation_policy=model.policy,
        wall_seconds=600,
        source=Source(
            path=source.name,
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            revision=REVISION,
        ),
    )
    module_spec = importlib.util.spec_from_file_location("platform_apl_demo", args.apl_demo)
    demo = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(demo)
    await demo.main(
        args.apl_checkout,
        output,
        request=request,
        source=source,
        models={model.name: model},
        backends={backend.name: backend},
    )
    summary = {
        "kind": "scripted-agentic-apl-ppm",
        "live_model_calls": 0,
        "candidate_origin": "first: deliberate zero output; second: developer-reviewed existing port",
        "split": model.manifest,
        "calls": ledger.snapshot()["consumed_calls"],
        "reviewers": reviewers,
        "publication_translation_success": False,
    }
    (output / "scripted-evidence.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apl-checkout", type=Path, required=True)
    parser.add_argument("--apl-demo", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewers", nargs="*", choices=["specialist", "adversarial"], default=[])
    asyncio.run(main(parser.parse_args()))
