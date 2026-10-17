"""The tutorial summary must reject altered evidence and mismatched replays."""

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples/ppm/tutorial_metrics.py"
SPEC = importlib.util.spec_from_file_location("tutorial_metrics", SCRIPT)
tutorial_metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tutorial_metrics)
MANIFEST = ROOT / "docs/fv3-study-registration.json"
EXPORT = ROOT / "research_artifacts/fv3-exploratory-v1/ppm-single-1"
NEW_MANIFEST = ROOT / "docs/ppm-orchestration-demo-20261016-registration.json"
NEW_EXPORT = ROOT / "research_artifacts/ppm-orchestration-demo-20261016/ppm-combined-1"
OPT_MANIFEST = ROOT / "docs/ppm-optimization-20261017a-registration.json"
OPT_EXPORT = ROOT / "research_artifacts/ppm-optimization-20261017a"


def test_recorded_ppm_metrics_are_hash_checked():
    result = tutorial_metrics.summarize(MANIFEST, EXPORT)
    assert result["accepted"] is True
    assert [attempt["failed_cases"] for attempt in result["development"]] == [12, 0]
    assert result["heldout"]["cases"] == 1368
    assert result["heldout"]["failed_cases"] == 0
    assert result["effort"]["calls"] == 2
    assert result["effort"]["reported_input_output_tokens"] == 69457


def test_fresh_combined_orchestration_metrics_are_reconciled():
    result = tutorial_metrics.summarize(NEW_MANIFEST, NEW_EXPORT)
    assert result["accepted"] is True
    assert result["specialist_roles"] == ["specialist", "adversarial"]
    assert len(result["development"]) == 1
    assert result["development"][0]["failed_cases"] == 0
    assert result["heldout"]["cases"] == 1368
    assert result["heldout"]["failed_cases"] == 0
    assert result["effort"]["calls"] == 4
    assert result["effort"]["reported_input_output_tokens"] == 151854


def test_optimization_metrics_bind_both_candidates_and_development_gate():
    result = tutorial_metrics.summarize(OPT_MANIFEST, OPT_EXPORT)
    assert result["accepted"] is True
    assert result["effort"]["calls"] == 5
    assert result["optimization"]["role"] == "acceleration"
    assert result["optimization"]["development_passed"] is True
    assert result["optimization"]["baseline_sha256"] != result["candidate_sha256"]
    assert result["optimization"]["candidate_sha256"] == result["candidate_sha256"]
    assert result["heldout"]["cases"] == 1368


def test_altered_candidate_is_rejected(tmp_path):
    copy = tmp_path / "trial"
    shutil.copytree(EXPORT, copy)
    (copy / "candidate.py").write_bytes((copy / "candidate.py").read_bytes() + b"\n# changed\n")
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        tutorial_metrics.summarize(MANIFEST, copy)


def test_replay_must_match_candidate_and_not_count_as_new_trial(tmp_path):
    result = tutorial_metrics.summarize(MANIFEST, EXPORT)
    replay = {
        "kind": "fixed-candidate-replay",
        "candidate_sha256": result["candidate_sha256"],
        "registration_sha256": result["registration_sha256"],
        "model_calls": 0,
        "counts_as_new_agent_trial": False,
        "split": "heldout",
        "evaluation": {
            "split_sha256": result["heldout"]["split_sha256"],
            "passed": True,
            "cases": 1368,
            "max_absolute_error": result["heldout"]["max_absolute_error"],
        },
    }
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(replay))
    assert tutorial_metrics.summarize(MANIFEST, EXPORT, path)["heldout_replay"]["passed"]
    replay["counts_as_new_agent_trial"] = True
    path.write_text(json.dumps(replay))
    with pytest.raises(ValueError, match="Replay does not match"):
        tutorial_metrics.summarize(MANIFEST, EXPORT, path)
