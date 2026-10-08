"""Prospective, correlated FV3 repair challenges with equal call ceilings."""

import hashlib
import random
from pathlib import Path

from nexus_atom_geos.mechanism.registration import specification as mechanism_specification


def specification(workspace):
    workspace = Path(workspace)
    geos = workspace / "nexus-atom-geos"
    spec = mechanism_specification(workspace)
    spec.update(
        schema="compound-defect-repair-v2",
        study_id="fv3-compound-v2",
        scope="Exploratory repair of four explicitly authored, correlated mutations of one accepted FV3 transport candidate; not fresh translation",
        hypothesis="With identical tools and four-call ceilings, sequential role-conditioned workers may or may not repair interacting defects more reliably than a general worker",
        selection="C: omitted x mass scaling; D: changed inner reconstruction order; E: C+D; F: C+D+the two earlier arithmetic reassociations. All four constructed before new live results and retained regardless of workflow outcomes.",
        cases={
            name: dict(
                path=f"research_artifacts/fv3-compound-v1-starts/{name}.py",
                sha256=hashlib.sha256(
                    (geos / f"research_artifacts/fv3-compound-v1-starts/{name}.py").read_bytes()
                ).hexdigest(),
                origin="explicitly authored compound-study mutation",
                defect_families=groups,
            )
            for name, groups in (
                ("C", ["mass"]),
                ("D", ["order"]),
                ("E", ["mass", "order"]),
                ("F", ["mass", "order", "arithmetic"]),
            )
        },
        primary="Final numerical acceptance of selected candidate, paired by starting source; all registered failures retained",
        interpretation="Four correlated repair cases, one observation per arm. Defect count is a construction label, not an established difficulty scale. Reuses a previously studied final split. No significance, fresh-translation, cross-model generalization or population-superiority claim.",
        stopping="Supersedes unrun compound-v1 after the v2 pilot exposed a progress-message parser defect. Same cases, order and limits; revised transport frozen before inference. Each trial at most once; no replacement on failure. No new trial after 2026-10-08T22:00:00Z. Stop on external model-access failure. Retain all unrun trials. Runs after v2 interface qualification; if that campaign has infrastructure failures, investigate before starting this study.",
    )
    spec["trials"] = [
        dict(id=f"compound-v2-{case}-{arm}", case=case, arm=arm)
        for case in spec["cases"]
        for arm in ("repair", "team")
    ]
    random.Random(2026100821).shuffle(spec["trials"])
    for relative in (
        "examples/research/compound_registration.py",
        "examples/research/compound_trial.py",
        "examples/research/run_compound_campaign.py",
        "research_artifacts/fv3-compound-v1-starts/construction.json",
    ):
        spec["implementation_sha256"]["geos/" + relative] = hashlib.sha256(
            (geos / relative).read_bytes()
        ).hexdigest()
    return spec
