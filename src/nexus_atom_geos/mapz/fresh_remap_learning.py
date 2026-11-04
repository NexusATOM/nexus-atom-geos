"""Freeze one phase of a prospective, sequential lesson-memory experiment."""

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
from . import fresh_remap, reference


def registration(*, study_id: str, phase: int, task: str, lessons: tuple[Path, ...],
                 model: str, apl_checkout: Path, apl_demo: Path,
                 reasoning: str = "medium", repeats: int = 3) -> dict:
    if (not study_id or phase not in (1, 2) or task != fresh_remap.TASKS[phase - 1]
            or not model or reasoning not in {"low", "medium", "high", "xhigh", "max"}
            or type(repeats) is not int or not 1 <= repeats <= 5):
        raise ValueError("Explicit sequential study phase, task, model and repeats required")
    if len(lessons) != phase:
        raise ValueError("Memory must gain exactly one staged lesson per phase")
    records = []
    guidance = []
    target_sha = hashlib.sha256(fresh_remap.extract(task).encode()).hexdigest()
    for path in lessons:
        role, text, lesson_id = load_staged_guidance_for_study(path)
        record = json.loads(path.read_text())
        if (role != "generate" or record["lesson_kind"] != "strategy"
                or record["origin_source_sha256"] == target_sha):
            raise ValueError("Memory lesson is not a transferable generate strategy")
        records.append({"id": lesson_id, "filename": path.name,
                        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "origin_source_sha256": record["origin_source_sha256"]})
        guidance.append(text)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate lesson")
    if phase == 2 and records[1]["origin_source_sha256"] != hashlib.sha256(
        fresh_remap.extract("remap_z").encode()
    ).hexdigest():
        raise ValueError("Second-stage lesson must come from remap_z")
    memory_text = "\n\n".join(
        f"Verified-experience hypothesis {i + 1} (experimental; test against source): {text}"
        for i, text in enumerate(guidance)
    )
    # Equalize the amount of extra prompt text without adding task-specific hints.
    neutral = NEUTRAL_GUIDANCE
    while len(neutral) < len(memory_text):
        neutral += "\n" + NEUTRAL_GUIDANCE
    prior = None
    if phase == 2:
        prior = ("Verified-experience hypothesis 1 (experimental; test against source): "
                 f"{guidance[0]}")
        # Compare the added lesson against a frozen earlier snapshot with
        # comparable guidance length; padding contains no translation advice.
        while len(prior) < len(memory_text):
            prior += "\n" + NEUTRAL_GUIDANCE
    development, heldout = fresh_remap.frozen_splits(task)
    repo = Path(__file__).resolve().parents[3]
    platform = repo.parent / "nexus-atom/packages"
    code_paths = (
        "src/geos_agents/agents.py", "src/nexus_atom_geos/evidence_learning.py",
        "src/nexus_atom_geos/kernel_evaluation.py",
        "src/nexus_atom_geos/mapz/fresh_remap.py",
        "src/nexus_atom_geos/mapz/fresh_remap_learning.py",
        "examples/research/fresh_remap_trial.py",
        "examples/research/register_fresh_remap_learning.py",
        "examples/research/screen_mapz_candidates.py",
    )
    platform_paths = {
        "controller/agentic.py": platform / "nexus-atom-controller/src/nexus_atom_translation/agentic.py",
        "controller/contracts.py": platform / "nexus-atom-controller/src/nexus_atom_translation/contracts.py",
        "agents/codex.py": platform / "nexus-atom-agents/src/nexus_atom_agents/codex.py",
        "hpc/sandbox.py": platform / "nexus-atom-hpc/src/nexus_atom_hpc/sandbox.py",
    }
    rng = random.Random(20261120 + phase)
    trials = []
    for repeat in range(1, repeats + 1):
        conditions = ("baseline", "neutral", "memory") if phase == 1 else (
            "baseline", "neutral", "prior", "memory"
        )
        block = [
            {"id": f"{study_id}-{task}-{condition}-{repeat}",
             "task": task, "condition": condition, "repeat": repeat}
            for condition in conditions
        ]
        rng.shuffle(block)
        trials.extend(block)
    return {
        "schema": "atom-geos-sequential-memory-phase-v1", "study_id": study_id,
        "phase": phase, "task": task, "memory": records,
        "memory_guidance": memory_text, "neutral_guidance": neutral,
        "prior_guidance": prior,
        "randomization_seed": 20261120 + phase,
        "apl_revision": subprocess.check_output(
            ["git", "-C", str(apl_checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "apl_dispatch_sha256": hashlib.sha256(apl_demo.read_bytes()).hexdigest(),
        "inference": {"requested_model": model, "reasoning": reasoning,
                      "nooa_version": importlib.metadata.version("nooa"),
                      "transport": "subscription-backed Codex through NOOA; no API fallback"},
        "per_trial_limits": {"wall_seconds": None, "calls": 12,
                             "candidates": 3, "max_output_tokens": 32768},
        "candidate_execution_limits": {
            "wall_seconds": fresh_remap.CANDIDATE_WALL_SECONDS,
            "cpu_seconds": fresh_remap.CANDIDATE_CPU_SECONDS,
            "max_output_bytes": 8_000_000,
        },
        "source": {"source_sha256": target_sha,
                   "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
                   "routine_sha256": hashlib.sha256(fresh_remap.routine(task).encode()).hexdigest(),
                   "development_sha256": fingerprint(development),
                   "heldout_sha256": fingerprint(heldout),
                   "development_cases": len(development), "heldout_cases": len(heldout)},
        "trials": trials, "maximum_study_calls": len(trials) * 12,
        "code_sha256": {
            **{p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in code_paths},
            **{n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in platform_paths.items()},
        },
        "analysis": {
            "primary": "Held-out acceptance per condition, paired within repeat",
            "secondary": "Calls, candidate iterations, tokens and elapsed time only among accepted matches",
            "sequential_rule": "Phase 2 may be registered only after phase 1 terminal evidence and a new source-grounded staged lesson; source and cases of phase 2 withheld from curator",
            "promotion": "Experimental memory only; no automatic production approval",
            "no_optional_stopping": True,
            "claim_scope": "Two fresh within-family tasks are a feasibility pilot, not proof of compounding improvement",
        },
    }
