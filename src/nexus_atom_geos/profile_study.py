"""Prospective paired PPM profile-guided generalist versus specialist study."""

import hashlib
from pathlib import Path

from .optimization_study import OBJECTIVE
from .optimization_study import specification as optimization_specification


def specification(
    *,
    study_id: str,
    model: str,
    reasoning: str = "medium",
    conditions: tuple[str, ...] = ("single", "combined"),
) -> dict:
    if (
        not conditions
        or len(set(conditions)) != len(conditions)
        or set(conditions) - {"single", "combined"}
    ):
        raise ValueError("Select unique registered profile conditions")
    spec = optimization_specification(study_id=study_id, model=model, reasoning=reasoning)
    spec["schema"] = "atom-ppm-profile-study-v1"
    template = spec["trials"][0]
    spec["trials"] = [
        {
            **template,
            "id": f"{study_id}-ppm-{condition}-1",
            "condition": condition,
            "reviewers": reviewers,
            "optimization_role": "RepositoryAgent"
            if condition == "single"
            else "AccelerationAgent",
        }
        for condition, reviewers in (
            ("single", ["self_review", "self_review_second"]),
            ("combined", ["specialist", "adversarial"]),
        )
        if condition in conditions
    ]
    if conditions != ("single", "combined"):
        spec["profile_conditions"] = list(conditions)
    spec["per_trial_limits"].update(calls=12, candidates=2, wall_seconds=1800)
    spec["maximum_study_calls"] = 12 * len(conditions)
    neutral_objective = OBJECTIVE.replace(
        "then let AccelerationAgent propose one separate optimized candidate",
        "then let the designated optimizer propose bounded optimized candidates",
    )
    spec["optimization"].update(
        objective=neutral_objective + " Supply measured baseline profile to the optimizer. "
        "Target at least 3x faster resident-input JAX execution than the numerically "
        "accepted JAX baseline on the registered CPU profiling cases, without "
        "changing scientific behavior. Measure rather than assert the result; "
        "select a revision only when all four order-balanced paired CPU timing "
        "runs show at least 3x speedup after numerical development acceptance.",
        stage="one measured profile, performance review, then up to three measured optimization proposals with feedback",
        selection="development and independent profiling-case numerical equivalence AND every paired timing ratio >=3.0; otherwise retain baseline",
        minimum_speedup=3.0,
        max_optimization_attempts=3,
        profiling_cases="eight distinct 32x8 and 64x16 synthetic resident-input CPU cases, disjoint from numerical splits",
        paired_runs=4,
        comparison="generalist self-review plus RepositoryAgent performance/optimization versus specialist Validation/Adversarial/Performance/Acceleration; same model and twelve-call ceiling",
        claim_scope="paired exploratory component study, not GEOS-wide acceleration or a proven multi-agent advantage",
    )
    for trial in spec["trials"]:
        trial["objective"] = spec["optimization"]["objective"].replace(
            "designated optimizer", trial["optimization_role"]
        )
    spec["roles"].update(
        performance="PerformanceAgent.review_translation_performance or RepositoryAgent.review_performance",
        acceleration="AccelerationAgent.optimize_translation or RepositoryAgent.optimize_translation",
    )
    spec["analysis"]["primary"] = (
        "per-condition held-out correctness and prespecified performance promotion; "
        "report all physical model calls, tokens, failures, and paired timing ratios"
    )
    if conditions == ("combined",):
        spec["analysis"]["comparison"] = (
            "Single prospective specialist follow-up; earlier single-proposal pilot is contextual"
        )
        spec["analysis"]["claim_scope"] = (
            "One bounded specialist goal-loop demonstration, not GEOS-wide performance "
            "or multi-agent superiority evidence"
        )
    root = Path(__file__).resolve().parents[2]
    for name in ("examples/research/benchmark_ppm.py",):
        spec["role_and_driver_files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return spec
