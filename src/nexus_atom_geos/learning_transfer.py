"""Frozen cross-routine study registration for one staged translation strategy."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
import subprocess
from pathlib import Path

from .complexity.reference import routine as complexity_routine
from .complexity.reference import verified_source as complexity_source
from .complexity.study import frozen_splits as complexity_splits
from .evidence_learning import load_staged_guidance_for_study
from .fillz.reference import verified_source as fillz_source
from .fillz.study import fingerprint
from .fillz.study import frozen_splits as fillz_splits

TASKS = ("fillz", "fill_gfs")
CONDITIONS = ("baseline", "strategy", "neutral")
NEUTRAL_GUIDANCE = (
    "This is a controlled translation task. Return a complete Python module in "
    "the required response field. Give functions clear names and keep comments "
    "brief and focused on what a reader needs to understand the interface. "
    "Organize imports at the top of the module and keep related helper functions "
    "near one another. Prefer descriptive local variable names to unexplained "
    "abbreviations. Avoid long narrative comments, unused helpers, and text "
    "outside the requested source field. Keep indentation consistent. Make the "
    "module readable to another engineer who will inspect it later. Where a "
    "helper is needed, give it a short docstring that describes its inputs and "
    "outputs. Preserve the requested public entry point. These presentation "
    "preferences do not change the scientific task, numerical criteria, source "
    "material, or external acceptance policy."
)


def routine_body(task: str) -> str:
    if task == "fillz":
        from .fillz.reference import extract

        body = extract(fillz_source())
        return body[body.index(" subroutine fillz(") : body.index(" end subroutine fillz") + len(" end subroutine fillz")]
    if task == "fill_gfs":
        return complexity_routine(complexity_source(task), task)
    raise ValueError("Unknown transfer task")


def registration(
    *, study_id: str, staged: Path, model: str, apl_checkout: Path,
    apl_demo: Path, reasoning: str = "medium", repeats: int = 3,
) -> dict:
    if not study_id or not model or reasoning not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Explicit study, model and supported reasoning are required")
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("Study blocks must be 1..10")
    role, guidance, lesson_id = load_staged_guidance_for_study(staged)
    if role != "generate":
        raise ValueError("This study preregisters a generate-role strategy only")
    record = json.loads(staged.read_text())
    if record.get("lesson_kind") != "strategy":
        raise ValueError("This study needs a staged strategy, not a rule")
    tasks = {}
    for task in TASKS:
        source = fillz_source() if task == "fillz" else complexity_source(task)
        dev, held = fillz_splits() if task == "fillz" else complexity_splits(task)
        tasks[task] = {
            "source_file_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(routine_body(task).encode()).hexdigest(),
            "development_sha256": fingerprint(dev),
            "heldout_sha256": fingerprint(held),
            "development_cases": len(dev),
            "heldout_cases": len(held),
        }
    if len({t["routine_sha256"] for t in tasks.values()}) != len(TASKS):
        raise ValueError("Transfer routines must have distinct source bodies")
    if any(t["source_file_sha256"] == record["origin_source_sha256"] for t in tasks.values()):
        raise ValueError("Transfer source cannot be the origin file")
    trials = []
    rng = random.Random(20261103)
    for repeat in range(1, repeats + 1):
        block = [
            {"id": f"{study_id}-{task}-{condition}-{repeat}", "task": task,
             "condition": condition, "repeat": repeat}
            for task in TASKS for condition in CONDITIONS
        ]
        rng.shuffle(block)
        trials.extend(block)
    repo = Path(__file__).resolve().parents[2]
    code_paths = (
        "src/geos_agents/agents.py",
        "src/nexus_atom_geos/evidence_learning.py",
        "src/nexus_atom_geos/learning_transfer.py",
        "src/nexus_atom_geos/nooa_translation.py",
        "src/nexus_atom_geos/kernel_evaluation.py",
        "src/nexus_atom_geos/fillz/validation.py",
        "src/nexus_atom_geos/fillz/reference.py",
        "src/nexus_atom_geos/complexity/validation.py",
        "src/nexus_atom_geos/complexity/reference.py",
        "examples/research/learning_transfer_trial.py",
    )
    controller = repo.parent / "nexus-atom/packages/nexus-atom-controller/src/nexus_atom_translation/agentic.py"
    return {
        "schema": "atom-geos-learning-transfer-v1",
        "study_id": study_id,
        "lesson_id": lesson_id,
        "lesson_record_sha256": hashlib.sha256(staged.read_bytes()).hexdigest(),
        "origin_source_sha256": record["origin_source_sha256"],
        "apl_revision": subprocess.check_output(
            ["git", "-C", str(apl_checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "apl_dispatch_sha256": hashlib.sha256(apl_demo.read_bytes()).hexdigest(),
        "role": role,
        "strategy_sha256": hashlib.sha256(guidance.encode()).hexdigest(),
        "neutral_guidance": NEUTRAL_GUIDANCE,
        "neutral_sha256": hashlib.sha256(NEUTRAL_GUIDANCE.encode()).hexdigest(),
        "inference": {
            "requested_model": model,
            "reasoning": reasoning,
            "nooa_version": importlib.metadata.version("nooa"),
            "transport": "subscription-backed Codex through NOOA; no API fallback",
        },
        "per_trial_limits": {"wall_seconds": 1800, "calls": 8, "candidates": 2},
        "tasks": tasks,
        "trials": trials,
        "randomization_seed": 20261103,
        "maximum_study_calls": len(trials) * 8,
        "code_sha256": {
            **{p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in code_paths},
            "nexus-atom-controller/agentic.py": hashlib.sha256(controller.read_bytes()).hexdigest(),
        },
        "analysis": {
            "primary": "Held-out acceptance by task and condition",
            "efficiency": "Physical calls among pairs where both arms are accepted",
            "secondary": "Candidate iterations, reported tokens, elapsed time, failed controls",
            "no_optional_stopping": True,
            "no_cross_model_claim": True,
        },
    }
