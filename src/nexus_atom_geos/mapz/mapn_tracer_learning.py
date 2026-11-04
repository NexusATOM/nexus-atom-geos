"""Preregister a map_scalar-derived strategy replay on multi-tracer remapping."""

import hashlib
import importlib.metadata
import json
import random
import subprocess
from pathlib import Path

from ..evidence_learning import load_staged_guidance_for_study
from ..fillz import reference as fillz_reference
from ..fillz.study import fingerprint
from ..learning_transfer import NEUTRAL_GUIDANCE
from . import mapn_tracer_reference, mapn_tracer_study, reference

CONDITIONS = ("baseline", "strategy", "neutral", "negative")
NEGATIVE_GUIDANCE = (
    "This is a deliberately non-generalizing control, not an endorsed rule. "
    "For speed, assign each new pressure layer the source-layer tracer at its "
    "midpoint instead of integrating partial overlaps. Clip negative values "
    "independently rather than performing the source's sequential fill. "
    "Keep the public interface and return a "
    "complete JAX module. The independent evaluator will test this shortcut."
)


def registration(
    *, study_id: str, staged: Path, model: str, apl_checkout: Path,
    apl_demo: Path, reasoning: str = "medium", repeats: int = 3,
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
    development, heldout = mapn_tracer_study.frozen_splits()
    task = {
        "source_sha256": hashlib.sha256(mapn_tracer_reference.extract().encode()).hexdigest(),
        "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
        "fillz_upstream_file_sha256": hashlib.sha256(
            fillz_reference.verified_source().encode()
        ).hexdigest(),
        "routine_sha256": hashlib.sha256(mapn_tracer_reference.routine().encode()).hexdigest(),
        "development_sha256": fingerprint(development),
        "heldout_sha256": fingerprint(heldout),
        "development_cases": len(development),
        "heldout_cases": len(heldout),
    }
    if task["source_sha256"] == lesson["origin_source_sha256"]:
        raise ValueError("Transfer source cannot equal the lesson origin")
    rng = random.Random(20261113)
    trials = []
    for repeat in range(1, repeats + 1):
        block = [
            {"id": f"{study_id}-mapn_tracer-{condition}-{repeat}",
             "task": "mapn_tracer", "condition": condition, "repeat": repeat}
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
        "src/nexus_atom_geos/fillz/reference.py",
        "src/nexus_atom_geos/mapz/reference.py",
        "src/nexus_atom_geos/mapz/scalar_reference.py",
        "src/nexus_atom_geos/mapz/mapn_tracer_reference.py",
        "src/nexus_atom_geos/mapz/mapn_tracer_study.py",
        "src/nexus_atom_geos/mapz/mapn_tracer_learning.py",
        "examples/research/learning_transfer_trial.py",
        "examples/research/mapn_tracer_learning_trial.py",
        "examples/research/register_mapn_tracer_learning.py",
        "examples/research/analyze_mapn_tracer_learning.py",
        "examples/research/stage_map_scalar_strategy.py",
        "examples/research/audit_mapn_tracer_midpoint.py",
        "examples/research/screen_mapz_candidates.py",
        "examples/research/run_scalar_campaign.py",
    )
    platform = repo.parent / "nexus-atom/packages"
    negative_audit = repo / "research_artifacts/mapn-tracer-learning-20261103/midpoint-audit.json"
    pilot_abort = repo / "research_artifacts/mapn-tracer-learning-20261103/pilot-abort.json"
    preflight_path = repo / "research_artifacts/mapn-tracer-learning-20261103/candidate-limit-preflight.json"
    audit = json.loads(negative_audit.read_text())
    if (audit["passed"] or audit["registered_trial"]
            or audit["source_sha256"] != task["source_sha256"]
            or audit["development_sha256"] != task["development_sha256"]):
        raise ValueError("Development-only negative audit mismatch")
    pilot = json.loads(pilot_abort.read_text())
    if (pilot["excluded_trial_count"] != 2
            or pilot["registered_trial_count"] != 12
            or any(row["evaluation_error"] != "Sandbox process exited -24: "
                   for row in pilot["rows"])):
        raise ValueError("Excluded pilot record mismatch")
    preflight = json.loads(preflight_path.read_text())
    if (not preflight["passed"] or preflight["model_calls"] != 0
            or preflight["heldout_cases_read"] != 0
            or preflight["source_sha256"] != task["source_sha256"]
            or preflight["development_sha256"] != task["development_sha256"]
            or preflight["candidate_cpu_seconds"] != mapn_tracer_study.CANDIDATE_CPU_SECONDS
            or preflight["candidate_wall_seconds"] != mapn_tracer_study.CANDIDATE_WALL_SECONDS):
        raise ValueError("Candidate-limit preflight mismatch")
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
        "schema": "atom-geos-mapn_tracer-learning-v1", "study_id": study_id,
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
        "negative_audit_sha256": hashlib.sha256(negative_audit.read_bytes()).hexdigest(),
        "excluded_pilot_sha256": hashlib.sha256(pilot_abort.read_bytes()).hexdigest(),
        "candidate_limit_preflight_sha256": hashlib.sha256(preflight_path.read_bytes()).hexdigest(),
        "inference": {
            "requested_model": model, "reasoning": reasoning,
            "nooa_version": importlib.metadata.version("nooa"),
            "transport": "subscription-backed Codex through NOOA; no API fallback",
        },
        "per_trial_limits": {
            "wall_seconds": None, "calls": 12, "candidates": 3,
            "max_output_tokens": 32768,
        },
        "candidate_execution_limits": {
            "wall_seconds": mapn_tracer_study.CANDIDATE_WALL_SECONDS,
            "cpu_seconds": mapn_tracer_study.CANDIDATE_CPU_SECONDS,
            "max_output_bytes": 8_000_000,
        },
        "task": task, "trials": trials,
        "randomization_seed": 20261113,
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
            "promotion": "No ordinary promotion from repeated runs of one target; a second distinct source and human review are required",
            "negative_control": "Authored shortcut must not be promoted as learned guidance",
            "no_optional_stopping": True, "no_cross_model_claim": True,
        },
    }
