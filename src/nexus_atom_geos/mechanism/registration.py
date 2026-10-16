"""A small prospective pilot of a post-hoc, shared-proposal defect task."""

import hashlib
import random
from pathlib import Path

from ..complexity.registration import INTERFACES
from ..complexity.study import frozen_splits
from ..fillz.study import fingerprint


def specification(workspace):
    workspace = Path(workspace)
    geos = workspace / "nexus-atom-geos"
    platform = workspace / "nexus-atom"
    roots = {"geos": geos, "platform": platform}
    files = {
        "geos": [
            *sorted((geos / "src/nexus_atom_geos/mechanism").glob("*.py")),
            geos / "examples/research/mechanism_trial.py",
            geos / "src/nexus_atom_geos/kernel_evaluation.py",
            *sorted((geos / "src/nexus_atom_geos/complexity").glob("*.py")),
        ],
        "platform": [
            platform / p
            for p in [
                "packages/nexus-atom-controller/examples/translation/apl_demo.py",
                "packages/nexus-atom-agents/src/nexus_atom_agents/nooa_codex.py",
                "packages/nexus-atom-agents/src/nexus_atom_agents/codex.py",
                "packages/nexus-atom-agents/src/nexus_atom_agents/budget.py",
                "packages/nexus-atom-hpc/src/nexus_atom_hpc/sandbox.py",
            ]
        ]
        + sorted(
            (platform / "packages/nexus-atom-controller/src/nexus_atom_translation").glob("*.py")
        ),
    }
    starts = {
        "A": "research_artifacts/fv3-complexity-v1/fv3-complexity-v1-fv_tp_2d-single-repair-1/candidate.py",
        "B": "research_artifacts/fv3-transport-arithmetic-audit/factored-mutant.py",
    }
    trials = [
        dict(id=f"mechanism-v2-{case}-{arm}", case=case, arm=arm)
        for case in starts
        for arm in ("repair", "checklist", "independent", "team")
    ]
    random.Random(2026100820).shuffle(trials)
    return dict(
        schema="shared-proposal-mechanism-v2",
        study_id="fv3-mechanism-v2",
        scope="Corrected-interface replication of the exploratory seeded-defect pilot, one accepted proposal and its controlled two-expression mutation; not fresh translation or independent algorithms",
        hypothesis="Executable probes can discover discrepancies missed by smoke tests; role specialization may or may not improve correction over common-tool single-agent workflows",
        selection="Both previously audited source states selected before pilot inference; no outcome-dependent trial selection or replacement",
        cases={
            k: dict(
                path=p,
                sha256=hashlib.sha256((geos / p).read_bytes()).hexdigest(),
                origin="previous accepted candidate"
                if k == "A"
                else "explicitly authored arithmetic mutation",
            )
            for k, p in starts.items()
        },
        blinded_context="Agents receive code, interface, smoke feedback and tools; not case labels, mutation explanation, prior audit reports or final-test inputs/results",
        interface=INTERFACES["fv_tp_2d"],
        final_split_sha256=fingerprint(frozen_splits("fv_tp_2d")[1]),
        final_cases=128,
        trials=trials,
        requested_model="gpt-6-sol",
        reasoning="medium",
        nooa_version="0.0.10",
        limits=dict(
            physical_calls=4,
            logical_actions=4,
            wall_seconds=1200,
            call_seconds=240,
            inspection_seconds=180,
            study_max_calls=32,
        ),
        resources="Common tools/checklist/source and four-call ceilings; actual token cost measured, not a hard token-budget or matched-compute claim",
        stopping="Each new v2 trial at most once; retain v1 outcomes separately. Corrections are jointly evaluated, not individually causally attributed. No new trial after 2026-10-08T22:00:00Z; stop on external model-access failure. All unrun/failing trials remain visible.",
        start_cutoff_utc="2026-10-08T22:00:00Z",
        primary="Final numerical acceptance of selected candidate, separately for retaining the valid control and correcting the mutation",
        secondary=[
            "executed failing probes",
            "candidate revision after counterexample",
            "introduced regressions",
            "physical calls",
            "reported tokens",
            "failure category",
        ],
        interpretation="Eight related intervention trials, one per case/arm. Same previously studied cases and final split, not new held-out generalization. No significance, population superiority, full-model physics, or new-model transfer claim. Prior 28-trial outcomes unchanged.",
        implementation_sha256={
            f"{label}/{p.relative_to(roots[label])}": hashlib.sha256(p.read_bytes()).hexdigest()
            for label, paths in files.items()
            for p in paths
        },
    )
