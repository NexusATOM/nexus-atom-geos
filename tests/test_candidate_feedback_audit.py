"""The public feedback audit must bind its diagnosis to saved evidence."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def load_audit():
    path = Path(__file__).resolve().parents[1] / "examples/research/audit_candidate_error_feedback.py"
    spec = importlib.util.spec_from_file_location("feedback_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.audit


def test_feedback_audit_resolves_exception_and_refuses_changed_candidate(tmp_path):
    audit = load_audit()
    trial = tmp_path / "trial"
    dev = trial / "component/experiments/example/development-1"
    evaluation = dev / "isolated-evaluation"
    candidate = evaluation / "candidate-input/candidate.py"
    candidate.parent.mkdir(parents=True)
    candidate.write_text("raise ValueError('example')\n")
    (trial / "trial.json").write_text(json.dumps({
        "status": "terminal", "trial": {"id": "example-trial"},
    }))
    (dev / "validation.json").write_text(json.dumps({
        "failure_class": "candidate_execution", "failed_cases": ["generic footer"],
    }))
    (evaluation / "manifest.json").write_text(json.dumps({
        "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
    }))
    (evaluation / "candidate.stderr").write_text(
        f'Traceback (most recent call last):\n  File "{candidate}", line 1\n'
        "ValueError: example\nFor simplicity, JAX filtered the traceback.\n"
    )
    result = audit(trial)
    assert result["rows"][0]["actionable_exception"] == "ValueError: example"
    candidate.write_text("different\n")
    with pytest.raises(ValueError, match="differs"):
        audit(trial)
