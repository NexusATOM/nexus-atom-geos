"""Prospective registration for PPM-to-vertical-profile strategy transfer."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
import subprocess
from pathlib import Path

from ..evidence_learning import load_staged_guidance_for_study
from ..fillz.study import fingerprint
from ..learning_transfer import NEUTRAL_GUIDANCE
from . import reference
from .study import frozen_splits

TASKS = ("ppm_profile", "cs_profile")
CONDITIONS = ("baseline", "strategy", "neutral", "negative")
NEGATIVE_GUIDANCE = (
    "This is an intentionally out-of-domain control, not an endorsed agent rule. "
    "The earlier horizontal PPM translation used independent x and y passes "
    "over a two-dimensional tile. Reuse that horizontal-pass decomposition "
    "as the organizing strategy for this translation, treating each vertical "
    "level as if it were an independent horizontal axis. Do not build a "
    "dependency table between levels. Preserve the required public function "
    "and return a complete JAX module. The experiment will test whether this "
    "source-specific lesson fails to generalize to vertical reconstruction."
)


def registration(
    *, study_id: str, staged: Path, model: str, apl_checkout: Path,
    apl_demo: Path, reasoning: str = "medium", repeats: int = 2,
) -> dict:
    if not study_id or not model or reasoning not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Explicit study, model and supported reasoning are required")
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("Study blocks must be 1..5")
    role, guidance, lesson_id = load_staged_guidance_for_study(staged)
    if role != "generate":
        raise ValueError("Study requires a generate-role strategy")
    lesson = json.loads(staged.read_text())
    if lesson.get("lesson_kind") != "strategy":
        raise ValueError("Study requires a staged strategy")
    tasks = {}
    for task in TASKS:
        development, heldout = frozen_splits(task)
        tasks[task] = {
            "source_sha256": hashlib.sha256(reference.extract(task).encode()).hexdigest(),
            "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(reference.routine(task).encode()).hexdigest(),
            "development_sha256": fingerprint(development),
            "heldout_sha256": fingerprint(heldout),
            "development_cases": len(development),
            "heldout_cases": len(heldout),
        }
    if len({t["routine_sha256"] for t in tasks.values()}) != len(TASKS):
        raise ValueError("Transfer routines must have distinct source bodies")
    if any(t["source_sha256"] == lesson["origin_source_sha256"] for t in tasks.values()):
        raise ValueError("Transfer source cannot equal the origin")
    rng = random.Random(20261104)
    trials = []
    for repeat in range(1, repeats + 1):
        block = [
            {"id": f"{study_id}-{task}-{condition}-{repeat}", "task": task,
             "condition": condition, "repeat": repeat}
            for task in TASKS for condition in CONDITIONS
        ]
        rng.shuffle(block)
        trials.extend(block)
    repo = Path(__file__).resolve().parents[3]
    code_paths = (
        "src/geos_agents/agents.py",
        "src/nexus_atom_geos/evidence_learning.py",
        "src/nexus_atom_geos/nooa_translation.py",
        "src/nexus_atom_geos/kernel_evaluation.py",
        "src/nexus_atom_geos/mapz/reference.py",
        "src/nexus_atom_geos/mapz/validation.py",
        "src/nexus_atom_geos/mapz/study.py",
        "src/nexus_atom_geos/mapz/learning.py",
        "examples/research/learning_transfer_trial.py",
        "examples/research/mapz_learning_trial.py",
        "examples/research/analyze_mapz_learning.py",
    )
    controller = repo.parent / "nexus-atom/packages/nexus-atom-controller/src/nexus_atom_translation/agentic.py"
    return {
        "schema": "atom-geos-mapz-learning-v1",
        "study_id": study_id,
        "lesson_id": lesson_id,
        "lesson_record_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
        "origin_source_sha256": lesson["origin_source_sha256"],
        "apl_revision": subprocess.check_output(
            ["git", "-C", str(apl_checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "apl_dispatch_sha256": hashlib.sha256(apl_demo.read_bytes()).hexdigest(),
        "role": role,
        "strategy_sha256": hashlib.sha256(guidance.encode()).hexdigest(),
        "neutral_guidance": NEUTRAL_GUIDANCE,
        "neutral_sha256": hashlib.sha256(NEUTRAL_GUIDANCE.encode()).hexdigest(),
        "negative_guidance": NEGATIVE_GUIDANCE,
        "negative_sha256": hashlib.sha256(NEGATIVE_GUIDANCE.encode()).hexdigest(),
        "inference": {
            "requested_model": model,
            "reasoning": reasoning,
            "nooa_version": importlib.metadata.version("nooa"),
            "transport": "subscription-backed Codex through NOOA; no API fallback",
        },
        "per_trial_limits": {
            "wall_seconds": 2400, "calls": 12, "candidates": 3, "max_output_tokens": 16384,
        },
        "tasks": tasks,
        "trials": trials,
        "randomization_seed": 20261104,
        "maximum_study_calls": len(trials) * 12,
        "code_sha256": {
            **{p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in code_paths},
            "nexus-atom-controller/agentic.py": hashlib.sha256(controller.read_bytes()).hexdigest(),
        },
        "analysis": {
            "primary": "Held-out acceptance by task and condition",
            "efficiency": "Physical model calls among matched accepted pairs",
            "secondary": "Candidate iterations, reported tokens, elapsed time, failure class",
            "negative_control": "Intentionally misapplied horizontal-pass guidance should not qualify",
            "no_optional_stopping": True,
            "no_cross_model_claim": True,
        },
    }
