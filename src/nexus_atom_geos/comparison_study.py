"""Prospective comparison of generation, numerical repair and role specialization."""

import hashlib
import importlib.util
import random
from pathlib import Path

from .nooa_study import specification as pilot_specification

INTERFACES = {
    "ppm": "checked_compute(q,c,spacing,*,axis,order,nested,grid_type,lim_fac). NumPy inputs, JAX CPU output shaped like c. Full normalized tile: along reconstruction axis q/spacing have n+6 entries, c has n+1, other dimension m. Axis 0 is xppm with q(-2:n+3,1:m), c(1:n+1,1:m); axis 1 is yppm with transposed layout. Preserve float32/64. Implement every original branch and boundary: n>=6, |c|<=1, spacing>0, orders 1..13 and -6..-1, nested true/false, grid_type 0/3, lim_fac=1.5. JAX 0.8.0; x64 enabled by harness. No host NumPy arithmetic for the kernel. Preserve LGPL provenance.",
    "fillz": "checked_compute(q,dp). NumPy inputs, JAX CPU output shaped like q. q shape (im,km,nq), dp shape (im,km), im/nq>=1, km>=2, dp finite positive. Match original fillz with DEV_GFS_PHYS undefined, including insufficient-mass behavior and sequential vertical transfers. Preserve float32/64. JAX 0.8.0; x64 enabled by harness. No host NumPy arithmetic for the kernel. Preserve LGPL provenance.",
}

PRECISION_CONTEXT = (
    " Reference compiler semantics: gfortran -O2 -cpp -ffree-line-length-none "
    "-fcheck=all -fno-fast-math -ffp-contract=off. For float64, also "
    "-fdefault-real-8 -fdefault-double-8; float32 uses default real precision. "
    "Evaluate literal constants and constant expressions in the corresponding "
    "reference precision; do not round float64 coefficients through float32."
)
INTERFACES = {name: text + PRECISION_CONTEXT for name, text in INTERFACES.items()}
ARMS = {
    "one-shot": ([], 1),
    "single-repair": ([], 2),
    "self-review": (["self_review", "self_review_second"], 2),
    "multi-agent": (["specialist", "adversarial"], 2),
}


def specification(*, study_id, model, reasoning="medium", repeats=2):
    spec = pilot_specification(study_id=study_id, model=model, reasoning=reasoning, repeats=repeats)
    spec["schema"] = "atom-role-comparison-v1"
    spec["per_trial_limits"]["wall_seconds"] = 1800
    spec["inference"]["timeout_seconds"] = 600
    spec["inference"]["response_contract"] = "direct typed object; no nested JSON string"
    spec["interfaces"] = INTERFACES
    spec["roles"].update(
        self_review="RepositoryAgent.review_translation",
        self_review_second="RepositoryAgent.review_translation",
    )
    spec["trials"] = []
    rng = random.Random(20261008)
    for repeat in range(1, repeats + 1):
        block = [
            dict(
                id=f"{study_id}-{kernel}-{arm}-{repeat}",
                kernel=kernel,
                condition=arm,
                repeat=repeat,
                reviewers=reviewers,
                candidate_limit=limit,
            )
            for kernel in ("ppm", "fillz")
            for arm, (reviewers, limit) in ARMS.items()
        ]
        rng.shuffle(block)
        spec["trials"].extend(block)
    spec["maximum_study_calls"] = 8 * len(spec["trials"])
    spec["analysis"].update(
        primary="Held-out acceptance: multi-agent versus self-review, within kernel; same 4-call round topology and 2-candidate ceiling",
        secondary="single-repair versus one-shot isolates availability of numerical repair; multi-agent versus single-repair reports overall workflow tradeoff",
        comparison="Four prospectively registered arms; common model, source, precision context, numerical splits and 1800-second/8-call ceilings",
        randomization="Seed 20261008; shuffled complete eight-trial blocks; repeat numbers are not model seeds",
        self_review="One repository role performs both independent critique passes with fresh histories, matching team context boundaries and call topology",
        claim_scope="Two-kernel exploratory comparison; no GEOS-wide or state-of-the-art claim from these repetitions",
        stopping="Run every registered trial once; no optional stopping on favorable results; external access interruptions are retained and remaining trials marked unrun",
        superiority="Do not assert superiority without a positive measured difference and uncertainty appropriate to independent trials; report ties and regressions",
        comparison_to_old="New protocol also fixes response contract and supplies compiler context; not a causal comparison against old studies",
    )
    root = Path(__file__).resolve().parents[2]
    for file in (
        "src/nexus_atom_geos/comparison_study.py",
        "examples/research/comparison_trial.py",
    ):
        spec["role_and_driver_files"][file] = hashlib.sha256((root / file).read_bytes()).hexdigest()
    module = "nexus_atom_translation.contracts"
    spec["platform_files"][module] = hashlib.sha256(
        Path(importlib.util.find_spec(module).origin).read_bytes()
    ).hexdigest()
    return spec
