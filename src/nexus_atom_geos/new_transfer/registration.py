"""Freeze a new-routine transfer cohort with repairable safety feedback."""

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
from . import reference, study

TASKS = reference.TASKS
CONDITIONS = ("baseline", "neutral", "memory1", "memory2", "memory3")
SEED = 20261105
SCREEN_RULES = (
    "Candidate safety contract: import only jax, jax.numpy, jax.lax, "
    "functools, operator, or math. Do not import NumPy, call getattr except "
    "to read an input dtype, use with blocks, file/network/process APIs, "
    "dynamic imports, or callbacks. Use jax.numpy and jax.lax for kernel "
    "arithmetic. The safety screen may reject a candidate before execution; "
    "if development feedback reports candidate-safety-screen, repair that "
    "specific issue in the next complete source module."
)
INTERFACES = {
    "ppm_limiters": (
        "checked_compute(dm,a4,*,lmt) -> one JAX array shaped like a4. "
        "Translate the supplied GEOS ppm_limiters routine. dm shape (n,), "
        "a4 shape (4,n), preserving input float32/float64. The limiter mode "
        "lmt is 0,1,2,or 3. Preserve equality branches, Fortran SIGN behavior, "
        "and the no-op mode. No prior JAX candidate is supplied."
    ),
    "steepz": (
        "checked_compute(a4,df2,dm,dq,dp,d4) -> one JAX array shaped like a4. "
        "Translate the supplied GEOS steepz routine. a4 shape (4,im,km); "
        "all other arrays shape (im,km), km>=9, with positive dp and d4. "
        "Preserve source loop bounds and the untouched PPM coefficients and "
        "boundary layers. Preserve input float32/float64. No prior JAX "
        "candidate is supplied."
    ),
    "copy_corners": (
        "checked_compute(q,*,direction,corners) -> one JAX array shaped like q. "
        "Translate the supplied GEOS copy_corners routine. q is a square "
        "2D tile of shape (n+6,n+6) with three halos on every side; source "
        "indices -2 through n+3 map to Python indices 0 through n+5. "
        "direction is 1 or 2; corners is a four-boolean tuple (SW,SE,NW,NE). "
        "The qualified source call uses npx=npy=n+1, nested=False and ng=3. "
        "Preserve interior values and the source's corner-copy order. "
        "Preserve input float32/float64. No prior JAX candidate is supplied."
    ),
}


def registration(*, study_id: str, lessons: tuple[Path, ...], model: str,
                 apl_checkout: Path, apl_demo: Path, reasoning="medium",
                 repeats=3) -> dict:
    if (not study_id or not model or len(lessons) != 3 or
            reasoning not in {"low", "medium", "high", "xhigh", "max"} or
            type(repeats) is not int or not 1 <= repeats <= 5):
        raise ValueError("Three lessons, explicit model and 1-5 repeats required")
    records, advice = [], []
    for path in lessons:
        role, guidance, identifier = load_staged_guidance_for_study(path)
        record = json.loads(path.read_text())
        if role != "generate" or record["lesson_kind"] != "strategy":
            raise ValueError("Only staged generate strategies are eligible")
        records.append({
            "id": identifier, "filename": path.name,
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "origin_source_sha256": record["origin_source_sha256"],
        })
        advice.append(guidance)
    if len({r["id"] for r in records}) != 3:
        raise ValueError("Duplicate lesson")
    expected_origins = (
        "ebb2aa05f50bf4ca1b396b41bf707eeefbe99f6869664a04fd9f2eb37693d5fb",
        "e127a87a9dc68041883f18ea971d1c2b38bc48c17c35386ffe6fdc67bec10dd0",
        "b4c8640b38694460ac287dd744d2ec9742e2b14c9facbe7a0067b7c852fab617",
    )
    if tuple(r["origin_source_sha256"] for r in records) != expected_origins:
        raise ValueError("Lessons do not follow mapn_tracer, remap_z, remap_2d")
    snapshots = {}
    for count in (1, 2, 3):
        snapshots[f"memory{count}"] = "\n\n".join(
            f"Experimental verified-experience hypothesis {i+1}; check against source: {advice[i]}"
            for i in range(count)
        )
    target_length = len(snapshots["memory3"])
    neutral = NEUTRAL_GUIDANCE
    while len(neutral) < target_length:
        neutral += "\n" + NEUTRAL_GUIDANCE
    for count in (1, 2):
        while len(snapshots[f"memory{count}"]) < target_length:
            snapshots[f"memory{count}"] += "\n" + NEUTRAL_GUIDANCE
    tasks = {}
    for task in TASKS:
        development, heldout = study.frozen_splits(task)
        source = reference.extract(task)
        source_sha = hashlib.sha256(source.encode()).hexdigest()
        if source_sha in {r["origin_source_sha256"] for r in records}:
            raise ValueError("Evaluation source overlaps lesson origin")
        tasks[task] = {
            "source_sha256": source_sha,
            "upstream_file_sha256": hashlib.sha256(reference.verified_source(task).encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(reference.routine(task).encode()).hexdigest(),
            "development_sha256": fingerprint(development),
            "heldout_sha256": fingerprint(heldout),
            "development_cases": len(development),
            "heldout_cases": len(heldout),
            "interface": INTERFACES[task] + " " + SCREEN_RULES,
        }
    rng = random.Random(SEED)
    trials = []
    for task in TASKS:
        for repeat in range(1, repeats + 1):
            block = [
                {"id": f"{study_id}-{task}-{condition}-{repeat}",
                 "task": task, "condition": condition, "repeat": repeat}
                for condition in CONDITIONS
            ]
            rng.shuffle(block)
            trials.extend(block)
    repo = Path(__file__).resolve().parents[3]
    platform = repo.parent / "nexus-atom/packages"
    code_paths = (
        "src/nexus_atom_geos/new_transfer/reference.py",
        "src/nexus_atom_geos/new_transfer/validation.py",
        "src/nexus_atom_geos/new_transfer/study.py",
        "src/nexus_atom_geos/new_transfer/registration.py",
        "src/nexus_atom_geos/inspected_feedback.py",
        "src/nexus_atom_geos/kernel_evaluation.py",
        "src/nexus_atom_geos/evidence_learning.py",
        "src/geos_agents/agents.py",
        "examples/research/register_new_transfer.py",
        "examples/research/new_transfer_trial.py",
        "examples/research/analyze_new_transfer.py",
        "examples/research/screen_mapz_candidates.py",
        "examples/research/run_scalar_campaign.py",
    )
    platform_paths = {
        "controller/agentic.py": platform / "nexus-atom-controller/src/nexus_atom_translation/agentic.py",
        "controller/contracts.py": platform / "nexus-atom-controller/src/nexus_atom_translation/contracts.py",
        "agents/codex.py": platform / "nexus-atom-agents/src/nexus_atom_agents/codex.py",
        "hpc/sandbox.py": platform / "nexus-atom-hpc/src/nexus_atom_hpc/sandbox.py",
    }
    return {
        "schema": "atom-geos-new-transfer-v1", "study_id": study_id,
        "tasks": tasks, "memory": records, "memory_guidance": snapshots,
        "neutral_guidance": neutral, "randomization_seed": SEED,
        "trials": trials,
        "apl_revision": subprocess.check_output(
            ["git", "-C", str(apl_checkout), "rev-parse", "HEAD"], text=True
        ).strip(),
        "apl_dispatch_sha256": hashlib.sha256(apl_demo.read_bytes()).hexdigest(),
        "inference": {
            "requested_model": model, "reasoning": reasoning,
            "nooa_version": importlib.metadata.version("nooa"),
            "transport": "subscription-backed Codex through NOOA; no paid API fallback",
        },
        "per_trial_limits": {"wall_seconds": None, "calls": 12,
                             "candidates": 3, "max_output_tokens": 32768},
        "candidate_execution_limits": {"wall_seconds": 3600, "cpu_seconds": 1800},
        "maximum_study_calls": len(trials) * 12,
        "code_sha256": {
            **{p: hashlib.sha256((repo / p).read_bytes()).hexdigest() for p in code_paths},
            **{name: hashlib.sha256(path.read_bytes()).hexdigest()
               for name, path in platform_paths.items()},
        },
        "analysis": {
            "primary": "Held-out acceptance by task and condition",
            "secondary": "Paired accepted-run calls, tokens, iterations and elapsed time; include curation calls in net effort",
            "safety_feedback": "Valid hash-bound screen rejection becomes development feedback; rejected candidate never executes",
            "comparison": "Memory3 versus earlier snapshots, baseline and length-matched neutral in all registered blocks",
            "stopping": "No outcome-dependent changes; all registered trials run unless external access or infrastructure fails",
            "claim_scope": "Three new GEOS entry points in two pinned source files; no GEOS-wide or cross-model claim",
            "promotion": "Lessons remain staged and experimental",
        },
    }
