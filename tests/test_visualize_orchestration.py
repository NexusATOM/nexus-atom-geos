"""The handoff viewer must reflect and verify retained agent evidence."""

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from nexus_atom_geos.handoffs import HandoffLog

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "examples/ppm/visualize_orchestration.py"
SPEC = importlib.util.spec_from_file_location("visualize_orchestration", SCRIPT)
viewer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(viewer)
EXPORT = ROOT / "research_artifacts/fv3-nooa-pilot-v1/ppm-single-1"
NEW_EXPORT = ROOT / "research_artifacts/ppm-orchestration-demo-20261016/ppm-combined-1"
OPTIMIZATION_EXPORT = ROOT / "research_artifacts/ppm-optimization-20261017a"
PROFILE_EXPORT = ROOT / "research_artifacts/ppm-profile-3x-20261017a/combined"
FORTRAN_EXPORT = ROOT / "research_artifacts/ppm-fresh-fortran-precision-20261017c"


def test_viewer_shows_recorded_two_attempt_translation_without_source():
    timeline = viewer.timeline(EXPORT)
    assert timeline["accepted"] is True
    assert timeline["agentic_attempts_recorded"] == 2
    assert [actor["name"] for actor in timeline["actors"] if actor["kind"] == "agent"] == [
        "RepositoryAgent"
    ]
    assert [e["label"] for e in timeline["events"] if "development" in e["label"]] == [
        "Attempt 1: development failed",
        "Attempt 2: development passed",
    ]
    html = viewer.page(timeline)
    assert "Play handoffs" in html
    assert "import jax" not in html


def test_viewer_rejects_tampered_agent_record(tmp_path):
    copy = tmp_path / "trial"
    shutil.copytree(EXPORT, copy)
    record = copy / "agent-1-generate.json"
    record.write_bytes(record.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Artifact hash mismatch"):
        viewer.timeline(copy)


def test_viewer_exposes_new_native_agent_events_when_export_has_them(tmp_path):
    copy = tmp_path / "trial"
    shutil.copytree(EXPORT, copy)
    handoffs = copy / "agent-records/handoffs.jsonl"
    HandoffLog(handoffs).append(
        {
            "task_id": "trial.1.generate",
            "capability": "translation.generate",
            "agent": "RepositoryAgent",
            "method": "translate",
            "input_sha256": "a" * 64,
            "output_sha256": "b" * 64,
            "status": "completed",
            "started_at_utc": "2026-10-17T12:00:00+00:00",
            "completed_at_utc": "2026-10-17T12:00:01+00:00",
            "elapsed_seconds": 1.0,
        }
    )
    summary_path = copy / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["artifact_sha256"]["agent-records/handoffs.jsonl"] = hashlib.sha256(
        handoffs.read_bytes()
    ).hexdigest()
    summary_path.write_text(json.dumps(summary))
    data = viewer.timeline(copy)
    assert data["native_agent_event_timestamps"] is True
    assert data["native_agent_handoffs"][0]["agent"] == "RepositoryAgent"
    assert data["logical_order_only"] is True  # APL/tool lanes still reconstructed.
    assert "Native GEOS role events" in viewer.page(data)
    assert "2026-10-17T12:00:00+00:00" in viewer.page(data)


def test_fresh_combined_view_contains_both_review_handoffs():
    data = viewer.timeline(NEW_EXPORT)
    assert data["accepted"] is True
    assert data["logical_agent_calls"] == 4
    assert {
        actor["name"]: actor["actions"] for actor in data["actors"] if actor["kind"] == "agent"
    } == {"RepositoryAgent": 2, "ValidationAgent": 1, "AdversarialAgent": 1}
    assert all(
        event["worker"] in {actor["name"] for actor in data["actors"]} for event in data["events"]
    )
    assert "ArchitectureAgent" in data["inactive_geos_specialists"]
    assert "ValidationAgent" not in data["inactive_geos_specialists"]
    assert any(event["to"] == "ValidationAgent" for event in data["events"])
    assert any(event["to"] == "AdversarialAgent" for event in data["events"])
    assert any(
        "index" in event["detail"].lower()
        for event in data["events"]
        if event["to"] in {"ValidationAgent", "AdversarialAgent"}
    )
    assert any(event["label"] == "Attempt 1: development passed" for event in data["events"])
    html = viewer.page(data)
    assert "AI agents invoked in this run" in html
    assert "working now" in html


def test_apl_projection_checks_receipt_and_artifact_hashes(tmp_path):
    summary = json.loads((NEW_EXPORT / "summary.json").read_text())
    report = {
        "apl_revision": summary["apl_revision"],
        "rejected_unexecuted_success_claims": 1,
        "completed_resume_unchanged": True,
        "result": {
            "receipt": {
                "request_id": summary["trial"]["id"],
                "request_sha256": "a" * 64,
                "execution_status": "completed",
            },
            "candidate_status": "validated",
            "target_met": True,
            "artifacts": [
                {"path": "candidate.py", "sha256": summary["artifact_sha256"]["candidate.py"]}
            ],
            "evaluations": [{"evaluator": "translation.numerical", "passed": True, "metrics": {}}],
        },
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    assert viewer.timeline(NEW_EXPORT, path)["apl_orchestration"]["numerical_passed"] is True
    report["result"]["artifacts"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="APL artifact hash disagrees"):
        viewer.timeline(NEW_EXPORT, path)


def test_optimization_trial_shows_acceleration_after_baseline_gate():
    data = viewer.timeline(OPTIMIZATION_EXPORT)
    labels = [event["label"] for event in data["events"]]
    assert (
        labels.index("Attempt 1: development passed")
        < labels.index("Propose accelerated JAX candidate")
        < labels.index("Optimized candidate: development passed")
    )
    assert labels.index("Optimized candidate: development passed") < labels.index(
        "Held-out acceptance"
    )
    agents = {
        actor["name"]: actor["actions"] for actor in data["actors"] if actor["kind"] == "agent"
    }
    assert agents == {
        "RepositoryAgent": 2,
        "ValidationAgent": 1,
        "AdversarialAgent": 1,
        "AccelerationAgent": 1,
    }
    assert "AccelerationAgent" not in data["inactive_geos_specialists"]


def test_profile_view_distinguishes_numerical_acceptance_from_missed_speedup():
    data = viewer.timeline(PROFILE_EXPORT)
    assert data["accepted"] is True
    assert any(
        event["label"] == "Performance gate: performance_rejected" for event in data["events"]
    )
    final = data["events"][-1]
    assert final["label"] == "Numerical translation accepted"
    assert "3× performance target missed" in final["detail"]


def test_fortran_target_view_records_actual_specialists_and_accepted_timing():
    data = viewer.timeline(FORTRAN_EXPORT)
    labels = [event["label"] for event in data["events"]]
    assert data["accepted"] is True
    assert "Interpret measured baseline profile" in labels
    assert "Performance gate: performance_accepted" in labels
    assert "Stage evidence-backed lesson" in labels
    assert labels.index("Performance gate: performance_accepted") < labels.index(
        "Held-out acceptance"
    )
    assert "1.01× performance target met" in data["events"][-1]["detail"]
    assert {"PerformanceAgent", "AccelerationAgent"} <= {
        actor["name"] for actor in data["actors"] if actor["kind"] == "agent"
    }
    geos_calls = {
        event["executor"]["method"]: event["executor"]["evidence"]
        for event in data["events"]
        if event["executor"]["kind"] == "agent"
    }
    assert geos_calls["RepositoryAgent.translate"] == "agent-1-revise.json"
    assert geos_calls["ValidationAgent.review_translation"] == "agent-1-specialist.json"
    assert geos_calls["AdversarialAgent.review_translation"] == "agent-1-adversarial.json"
    assert geos_calls["PerformanceAgent.review_translation_performance"] == (
        "agent-optimization-performance.json"
    )
    assert geos_calls["AccelerationAgent.optimize_translation"] == (
        "agent-optimization-1-acceleration.json"
    )
    assert geos_calls["EvidenceCuratorAgent.propose_lesson"] == ("curation/staged-lesson.json")
    assert all(
        event["executor"]["kind"] != "agent"
        for event in data["events"]
        if event["worker"]
        in {"APL orchestrator", "Fortran + JAX evaluator", "CPU performance evaluator"}
    )
    page = viewer.page(data)
    assert "GEOS agent:" in page
    assert "nexus-atom-geos /" in page


def test_agent_executor_rejects_recorded_role_mismatch():
    with pytest.raises(ValueError, match="Recorded GEOS agent differs"):
        viewer.agent_executor(
            {"rationale": "NOOA ValidationAgent.review_translation; advisory output"},
            "RepositoryAgent",
            "agent-1-generate.json",
        )


def test_optimization_apl_projection_rejects_changed_objective(tmp_path):
    summary = json.loads((OPTIMIZATION_EXPORT / "summary.json").read_text())
    report = {
        "apl_revision": summary["apl_revision"],
        "orchestration_objective": "unregistered performance objective",
        "rejected_unexecuted_success_claims": 1,
        "completed_resume_unchanged": True,
        "result": {
            "receipt": {
                "request_id": summary["trial"]["id"],
                "request_sha256": "a" * 64,
                "execution_status": "completed",
            },
            "candidate_status": "validated",
            "target_met": True,
            "artifacts": [],
            "evaluations": [{"evaluator": "translation.numerical", "passed": True, "metrics": {}}],
        },
    }
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="APL objective disagrees"):
        viewer.timeline(OPTIMIZATION_EXPORT, path)


@pytest.mark.parametrize(
    "optimizer,reviewer",
    [("AccelerationAgent", "PerformanceAgent"), ("RepositoryAgent", "RepositoryAgent")],
)
def test_profiled_view_names_actual_optimization_roles_and_timing_gate(
    tmp_path, optimizer, reviewer
):
    records = {
        "optimization.json": {
            "baseline_sha256": "a" * 64,
            "candidate_sha256": "b" * 64,
            "status": "performance_rejected",
            "minimum_speedup": 3.0,
        },
        "development-profile.json": {
            "candidate_sha256": "a" * 64,
            "median_seconds_by_case": {"case": 1.0},
        },
        "agent-optimization-performance.json": {"proposal": {"review": "Measured profile review"}},
        "agent-optimization-acceleration.json": {"proposal": {"source": "def compute(): pass"}},
        "performance-comparison.json": {"speedup": 0.88},
    }
    hashes = {}
    for name, value in records.items():
        path = tmp_path / name
        path.write_text(json.dumps(value))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "trial": {"id": "profile-fixture", "kernel": "ppm", "optimization_role": optimizer},
                "accepted": True,
                "candidate_status": "validated",
                "artifact_sha256": hashes,
            }
        )
    )
    data = viewer.timeline(tmp_path)
    agents = {actor["name"] for actor in data["actors"] if actor["kind"] == "agent"}
    assert optimizer in agents and reviewer in agents
    assert {event["worker"] for event in data["events"]} <= {
        actor["name"] for actor in data["actors"]
    }
    assert any(
        event["label"] == "Performance gate: performance_rejected" for event in data["events"]
    )


def test_goal_loop_view_shows_feedback_and_each_acceleration_attempt(tmp_path):
    attempts = [
        {
            "attempt": 1,
            "status": "performance_rejected",
            "candidate_sha256": "b" * 64,
            "speedup": 0.8,
        },
        {
            "attempt": 2,
            "status": "performance_accepted",
            "candidate_sha256": "c" * 64,
            "speedup": 3.2,
        },
    ]
    records = {
        "optimization.json": {
            "baseline_sha256": "a" * 64,
            "minimum_speedup": 3.0,
            "max_optimization_attempts": 2,
            "attempts": attempts,
        },
        "agent-optimization-1-acceleration.json": {"proposal": {"source": "first"}},
        "agent-optimization-2-acceleration.json": {"proposal": {"source": "second"}},
        "performance-comparison-1.json": {"speedup": 0.8},
        "performance-comparison-2.json": {"speedup": 3.2},
    }
    hashes = {}
    for name, value in records.items():
        path = tmp_path / name
        path.write_text(json.dumps(value))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "summary.json").write_text(
        json.dumps(
            {
                "trial": {
                    "id": "goal-fixture",
                    "kernel": "ppm",
                    "optimization_role": "AccelerationAgent",
                },
                "accepted": True,
                "candidate_status": "validated",
                "performance_target_met": True,
                "artifact_sha256": hashes,
            }
        )
    )
    data = viewer.timeline(tmp_path)
    labels = [event["label"] for event in data["events"]]
    assert (
        labels.index("Attempt 1: propose accelerated JAX candidate")
        < labels.index("Attempt 2: measured feedback to optimizer")
        < labels.index("Attempt 2: propose accelerated JAX candidate")
    )
    assert labels.count("Performance gate: performance_rejected") == 1
    assert labels.count("Performance gate: performance_accepted") == 1
