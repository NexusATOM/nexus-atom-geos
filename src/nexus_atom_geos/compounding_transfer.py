"""Prospective fresh-run evaluation of accumulated GEOS translation lessons.

The origin translations predate this cohort. Evaluation tasks have been used in
earlier studies, so this measures fresh-run cross-routine transfer, not blind
discovery of previously unknown source. Every arm and repeat is frozen before
the first evaluation call.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import random
import subprocess
from pathlib import Path

from .complexity import reference, study
from .complexity.registration import INTERFACES
from .evidence_learning import load_staged_guidance_for_study
from .fillz.study import fingerprint
from .learning_transfer import NEUTRAL_GUIDANCE

TASKS = ("pert_ppm", "fill_gfs", "fv_tp_2d")
CONDITIONS = ("baseline", "neutral", "memory1", "memory2", "memory3")
SEED = 20261104


def registration(*, study_id: str, lessons: tuple[Path, ...], model: str,
                 apl_checkout: Path, apl_demo: Path, reasoning: str = "medium",
                 repeats: int = 3) -> dict:
    if (not study_id or not model or len(lessons) != 3 or
            reasoning not in {"low", "medium", "high", "xhigh", "max"} or
            type(repeats) is not int or not 1 <= repeats <= 5):
        raise ValueError("Three lessons, explicit model and 1-5 repeats required")
    records, advice = [], []
    for path in lessons:
        role, guidance, identifier = load_staged_guidance_for_study(path)
        record = json.loads(path.read_text())
        if role != "generate" or record["lesson_kind"] != "strategy":
            raise ValueError("Only evidence-grounded generate strategies are eligible")
        records.append({
            "id": identifier, "filename": path.name,
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "origin_source_sha256": record["origin_source_sha256"],
        })
        advice.append(guidance)
    if len({r["id"] for r in records}) != 3:
        raise ValueError("Lessons must be distinct")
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
        source = reference.verified_source(task)
        if hashlib.sha256(source.encode()).hexdigest() in expected_origins:
            raise ValueError("Evaluation source overlaps lesson origin")
        tasks[task] = {
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "extraction_sha256": hashlib.sha256(reference.extract(task).encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(reference.routine(source, task).encode()).hexdigest(),
            "development_sha256": fingerprint(development),
            "heldout_sha256": fingerprint(heldout),
            "development_cases": len(development),
            "heldout_cases": len(heldout),
            "interface": INTERFACES[task],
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
    repo = Path(__file__).resolve().parents[2]
    platform = repo.parent / "nexus-atom/packages"
    code_paths = (
        "src/nexus_atom_geos/compounding_transfer.py",
        "src/nexus_atom_geos/complexity/reference.py",
        "src/nexus_atom_geos/complexity/study.py",
        "src/nexus_atom_geos/complexity/validation.py",
        "src/nexus_atom_geos/kernel_evaluation.py",
        "src/nexus_atom_geos/evidence_learning.py",
        "src/geos_agents/agents.py",
        "examples/research/register_compounding_transfer.py",
        "examples/research/compounding_transfer_trial.py",
        "examples/research/analyze_compounding_transfer.py",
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
        "schema": "atom-geos-compounding-transfer-v1", "study_id": study_id,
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
            "secondary": "Paired accepted-run physical calls, reported tokens, candidate iterations, elapsed time; include all curation calls in net accounting",
            "comparison": "Cumulative memory3 versus memory2/memory1/neutral/baseline; no outcome-dependent stopping",
            "selection_caveat": "These three routines were evaluated in earlier studies; every candidate in this cohort is newly generated from source, but task selection is not blind to earlier work",
            "promotion": "Staged hypotheses are experimental, not production guidance",
            "claim_scope": "Cross-routine fresh-run evidence only, not proof of GEOS-wide or cross-model compounding",
        },
    }
