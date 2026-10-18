import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from nexus_atom_geos.handoffs import HandoffLog

spec = importlib.util.spec_from_file_location(
    "export_trial", Path(__file__).parents[1] / "examples/research/export_trial.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path, *, status="terminal", candidate="def compute(): return 1\n"):
    root = tmp_path / "private"
    experiment = root / "component/experiments/one"
    experiment.mkdir(parents=True)
    (root / "trial.json").write_text(
        json.dumps({"status": status, "ledger": {"consumed_calls": 0}})
    )
    (experiment / "candidate.py").write_text(candidate)
    (experiment / "reference.json").write_text("PRIVATE ORACLE")
    (root / "apl-source").mkdir()
    (root / "apl-source/private.py").write_text("PRIVATE APL")
    return root


def test_export_preserves_candidate_bytes_without_oracles_or_apl(tmp_path):
    root = fixture(tmp_path)
    out = tmp_path / "public"
    summary = module.export_trial(root, out)
    assert (out / "candidate.py").read_bytes() == b"def compute(): return 1\n"
    assert (
        summary["artifact_sha256"]["candidate.py"]
        == hashlib.sha256((out / "candidate.py").read_bytes()).hexdigest()
    )
    assert not any(b"PRIVATE" in f.read_bytes() for f in out.rglob("*") if f.is_file())
    assert summary["dollar_cost"] is None
    with pytest.raises(FileExistsError):
        module.export_trial(root, out)


def test_export_includes_verified_native_handoffs_and_semantics(tmp_path):
    root = fixture(tmp_path)
    log = HandoffLog(root / "component/experiments/one/agent-records/handoffs.jsonl")
    log.append(
        {
            "task_id": "one.1.generate",
            "capability": "translation.generate",
            "agent": "RepositoryAgent",
            "method": "translate",
            "input_sha256": "a" * 64,
            "output_sha256": "b" * 64,
            "status": "completed",
        }
    )
    (root / "source-semantics.json").write_text('{"schema":"atom-geos-ppm-semantics-v1"}')
    out = tmp_path / "public"
    summary = module.export_trial(root, out)
    assert "agent-records/handoffs.jsonl" in summary["artifact_sha256"]
    assert HandoffLog(out / "agent-records/handoffs.jsonl").verify()[0]["agent"] == (
        "RepositoryAgent"
    )
    assert "source-semantics.json" in summary["artifact_sha256"]
    corrupt = root / "component/experiments/one/agent-records/handoffs.jsonl"
    corrupt.write_text(corrupt.read_text().replace("RepositoryAgent", "ValidationAgent"))
    with pytest.raises(ValueError, match="hash chain"):
        module.export_trial(root, tmp_path / "bad-export")


@pytest.mark.parametrize(
    "status,candidate", [("running", "ok"), ("terminal", "# /Users/operator/secret")]
)
def test_incomplete_or_local_path_export_fails_before_writing(tmp_path, status, candidate):
    root = fixture(tmp_path, status=status, candidate=candidate)
    out = tmp_path / "public"
    with pytest.raises(ValueError):
        module.export_trial(root, out)
    assert not out.exists()


def test_failed_response_keeps_failure_but_reports_observed_usage(tmp_path):
    root = fixture(tmp_path)
    state = json.loads((root / "trial.json").read_text())
    state["ledger"]["consumed_calls"] = 2  # One missing receipt remains unknown.
    (root / "trial.json").write_text(json.dumps(state))
    record = root / "component/experiments/one/agent-records/codex-failed"
    record.mkdir(parents=True)
    (record / "receipt.json").write_text(
        json.dumps({"task_id": "exp.1.revise", "status": "failed", "usage": None})
    )
    (record / "request.json").write_text("{}")
    response = '{"proposal_json":"raw code, not a JSON object"}'
    (record / "events.jsonl").write_text(
        "\n".join(
            json.dumps(event)
            for event in [
                {"type": "item.completed", "item": {"type": "agent_message", "text": response}},
                {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
            ]
        )
    )
    out = tmp_path / "export"
    summary = module.export_trial(root, out)
    assert summary["reported_tokens"] == 15
    assert summary["calls_with_unknown_usage"] == 1
    assert summary["inference"][0]["status"] == "failed"
    assert summary["inference"][0]["usage"] is None
    assert (out / "responses/1.revise.txt").read_text() == response


def test_nooa_export_accounts_physical_calls_and_preserves_response(tmp_path):
    root = fixture(tmp_path)
    state = json.loads((root / "trial.json").read_text())
    state.update(candidate_runtime="nooa", physical_inference_ledger={"consumed_calls": 2})
    state["ledger"]["consumed_calls"] = 1
    (root / "trial.json").write_text(json.dumps(state))
    record = root / "inference/codex-test"
    record.mkdir(parents=True)
    (record / "receipt.json").write_text(
        json.dumps({"task_id": "opaqueid", "call_number": 1, "status": "completed"})
    )
    (record / "request.json").write_text('{"evidence":{"messages":[]}}')
    (record / "events.jsonl").write_text(
        json.dumps({"type": "turn.completed", "usage": {"input_tokens": 8, "output_tokens": 3}})
    )
    out = tmp_path / "export-nooa"
    summary = module.export_trial(root, out)
    assert summary["consumed_calls"] == 2
    assert summary["logical_agent_calls"] == 1
    assert summary["reported_tokens"] == 11
    assert summary["calls_with_unknown_usage"] == 1
    assert (out / "requests/inference-001.json").read_bytes() == (
        record / "request.json"
    ).read_bytes()


def test_error_metadata_redacts_paths_without_changing_private_record(tmp_path):
    root = fixture(tmp_path)
    path = root / "trial.json"
    state = json.loads(path.read_text())
    error = 'TypeError in "/private/tmp/case/candidate.py": incompatible shapes'
    state["error"] = error
    path.write_text(json.dumps(state))
    summary = module.export_trial(root, tmp_path / "public")
    assert "/private/tmp" not in summary["error"]
    assert "incompatible shapes" in summary["error"]
    assert summary["private_error_sha256"] == hashlib.sha256(error.encode()).hexdigest()
    assert json.loads(path.read_text())["error"] == error


def test_profiled_trial_exports_measurement_summaries_without_oracle_arrays(tmp_path):
    root = fixture(tmp_path)
    experiment = root / "component/experiments/one"
    (experiment / "development-profile.json").write_text('{"candidate_sha256":"abc"}')
    (experiment / "performance-comparison.json").write_text('{"speedup":0.88,"comparable":true}')
    (experiment / "optimization.json").write_text(
        '{"status":"performance_rejected","minimum_speedup":3.0,"speedup":0.88}'
    )
    pair = experiment / "performance-comparison/pair-01"
    pair.mkdir(parents=True)
    (pair / "summary.json").write_text('{"ratio":0.88}')
    (pair / "private-oracle.json").write_text("PRIVATE ORACLE")
    out = tmp_path / "public"
    summary = module.export_trial(root, out)
    assert summary["optimization"]["minimum_speedup"] == 3.0
    assert summary["performance_target_met"] is False
    assert "numerical translation" in summary["accepted_scope"]
    assert (out / "performance-comparison/pair-01/summary.json").exists()
    assert not (out / "performance-comparison/pair-01/private-oracle.json").exists()
    assert "resident-input JAX CPU timing" in summary["limitations"][-1]


def test_goal_loop_export_keeps_every_measured_attempt(tmp_path):
    root = fixture(tmp_path)
    experiment = root / "component/experiments/one"
    (experiment / "optimization.json").write_text(
        json.dumps(
            {
                "status": "performance_accepted",
                "minimum_speedup": 3.0,
                "max_optimization_attempts": 2,
                "attempts": [
                    {
                        "attempt": 1,
                        "status": "performance_rejected",
                        "speedup": 0.8,
                        "comparable": True,
                    },
                    {
                        "attempt": 2,
                        "status": "performance_accepted",
                        "speedup": 3.2,
                        "comparable": True,
                    },
                ],
            }
        )
    )
    for number in (1, 2):
        development = experiment / f"optimization-development-{number}"
        development.mkdir()
        (development / "candidate.py").write_text(f"def compute(): return {number}\n")
        comparison = experiment / f"performance-comparison-{number}"
        (comparison / "pair-01").mkdir(parents=True)
        (comparison / "pair-01/summary.json").write_text('{"ratio":1.0}')
        (experiment / f"performance-comparison-{number}.json").write_text(
            json.dumps({"speedup": 0.8 if number == 1 else 3.2})
        )
    out = tmp_path / "public"
    summary = module.export_trial(root, out)
    assert summary["performance_target_met"] is True
    assert summary["best_measured_speedup"] == 3.2
    assert summary["accepted_scope"].startswith("combined numerical")
    assert len(summary["optimization"]["attempts"]) == 2
    for number in (1, 2):
        assert (out / f"optimization-development-{number}/candidate.py").is_file()
        assert (out / f"performance-comparison-{number}.json").is_file()
        assert (out / f"performance-comparison-{number}/pair-01/summary.json").is_file()
