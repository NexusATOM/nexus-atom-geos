"""Preregister a prospective mappm-derived strategy replay on map_scalar."""

import hashlib
import importlib.metadata
import json
import random
import subprocess
from pathlib import Path

from ..evidence_learning import load_staged_guidance_for_study
from ..fillz.study import fingerprint
from ..learning_transfer import NEUTRAL_GUIDANCE
from . import map_scalar_reference, map_scalar_study, reference

CONDITIONS = ("baseline", "strategy", "neutral", "negative")
NEGATIVE_GUIDANCE = (
    "This is a deliberately non-generalizing control, not an endorsed rule. "
    "For speed, ignore optional top and bottom extension branches and assign "
    "each new pressure layer the old-layer value at its midpoint instead of "
    "integrating partial overlaps. Keep the public interface and return a "
    "complete JAX module. The independent evaluator will test this shortcut."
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
    development, heldout = map_scalar_study.frozen_splits()
    task = {
        "source_sha256": hashlib.sha256(map_scalar_reference.extract().encode()).hexdigest(),
        "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
        "routine_sha256": hashlib.sha256(map_scalar_reference.routine().encode()).hexdigest(),
        "development_sha256": fingerprint(development),
        "heldout_sha256": fingerprint(heldout),
        "development_cases": len(development),
        "heldout_cases": len(heldout),
    }
    if task["source_sha256"] == lesson["origin_source_sha256"]:
        raise ValueError("Transfer source cannot equal the lesson origin")
    rng = random.Random(20261107)
    trials = []
    for repeat in range(1, repeats + 1):
        block = [
            {"id": f"{study_id}-map_scalar-{condition}-{repeat}",
             "task": "map_scalar", "condition": condition, "repeat": repeat}
            for condition in CONDITIONS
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
        "src/nexus_atom_geos/mapz/map_scalar_reference.py",
        "src/nexus_atom_geos/mapz/map_scalar_study.py",
        "src/nexus_atom_geos/mapz/map_scalar_learning.py",
        "examples/research/learning_transfer_trial.py",
        "examples/research/map_scalar_learning_trial.py",
        "examples/research/register_map_scalar_learning.py",
        "examples/research/analyze_map_scalar_learning.py",
        "examples/research/stage_mappm_strategy.py",
        "examples/research/screen_mapz_candidates.py",
        "examples/research/run_scalar_campaign.py",
    )
    platform = repo.parent / "nexus-atom/packages"
    platform_paths = {
        "nexus-atom-controller/agentic.py": platform / "nexus-atom-controller/src/nexus_atom_translation/agentic.py",
        "nexus-atom-controller/contracts.py": platform / "nexus-atom-controller/src/nexus_atom_translation/contracts.py",
        "nexus-atom-controller/service.py": platform / "nexus-atom-controller/src/nexus_atom_translation/service.py",
        "nexus-atom-controller/engine.py": platform / "nexus-atom-controller/src/nexus_atom_controller/engine.py",
        "nexus-atom-core/contracts.py": platform / "nexus-atom-core/src/nexus_atom_core/contracts.py",
        "nexus-atom-agents/codex.py": platform / "nexus-atom-agents/src/nexus_atom_agents/codex.py",
        "nexus-atom-hpc/sandbox.py": platform / "nexus-atom-hpc/src/nexus_atom_hpc/sandbox.py",
    }
    return {
        "schema": "atom-geos-map_scalar-learning-v1", "study_id": study_id,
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
            "requested_model": model, "reasoning": reasoning,
            "nooa_version": importlib.metadata.version("nooa"),
            "transport": "subscription-backed Codex through NOOA; no API fallback",
        },
        "per_trial_limits": {
            "wall_seconds": None, "calls": 12, "candidates": 3,
            "max_output_tokens": 32768,
        },
        "task": task, "trials": trials,
        "randomization_seed": 20261107,
        "maximum_study_calls": len(trials) * 12,
        "code_sha256": {
            **{p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in code_paths},
            **{name: hashlib.sha256(path.read_bytes()).hexdigest()
               for name, path in platform_paths.items()},
        },
        "analysis": {
            "primary": "Held-out acceptance by condition",
            "efficiency": "Physical calls among matched accepted triples",
            "secondary": "Candidate iterations, reported tokens, elapsed, failure class",
            "promotion": "Guided must beat both baseline and neutral on matched tasks",
            "negative_control": "Authored shortcut must not be promoted as learned guidance",
            "no_optional_stopping": True, "no_cross_model_claim": True,
        },
    }
