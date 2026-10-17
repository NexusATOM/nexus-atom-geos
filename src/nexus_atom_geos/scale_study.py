"""Prospective fine-tile continuation of the pinned GEOS PPM acceleration goal."""

import hashlib
from pathlib import Path

from .ppm.scaling import cases
from .ppm.study import fingerprint
from .profile_study import specification as profile_specification

SEED_SHA256 = "39bc2fdc65e71da8ec85d6ef52fa80f6c01e52629f2f3bd06b3b256172bbb04c"
SEED_ARTIFACT = "research_artifacts/ppm-goal-loop-20261017a/combined/development-1/candidate.py"


def specification(*, study_id: str, model: str, reasoning: str = "medium") -> dict:
    spec = profile_specification(
        study_id=study_id, model=model, reasoning=reasoning, conditions=("combined",)
    )
    spec["schema"] = "atom-ppm-scale-study-v1"
    spec["seed_candidate"] = {"sha256": SEED_SHA256, "artifact": SEED_ARTIFACT}
    spec["per_trial_limits"].update(calls=7, candidates=1, wall_seconds=3600)
    spec["maximum_study_calls"] = 7
    spec["optimization"].update(
        max_optimization_attempts=5,
        profiling_cases="eight independent 256x64 and 512x128 smooth order-9 nested CPU tiles",
        stage="registered baseline seed, new fine-tile profile, performance review, up to five measured proposals",
        claim_scope="exploratory CPU resolution scaling; no GEOS-wide or GPU acceleration claim",
    )
    spec["analysis"].update(
        comparison="Continuation from the prior numerically accepted baseline; no new translation or multi-agent superiority claim",
        claim_scope="Fine-tile acceleration attempt; report every proposal and each resolution separately",
    )
    spec["scale_cases_sha256"] = fingerprint(list(cases()))
    root = Path(__file__).resolve().parent
    spec["evaluator_files"]["ppm/scaling.py"] = hashlib.sha256(
        (root / "ppm/scaling.py").read_bytes()
    ).hexdigest()
    spec["trials"][0]["objective"] += (
        " Continue from the hash-pinned, numerically accepted prior translation. "
        "The new timing profile uses finer 256x64 and 512x128 tiles; preserve the "
        "3x gate and report speedups separately by resolution."
    )
    return spec
