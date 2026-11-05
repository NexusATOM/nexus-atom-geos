"""Rejected candidates must be repairable without ever being executed."""

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nexus_atom_geos.inspected_feedback import InspectedFeedbackModel


class DummyModel:
    def __init__(self):
        self.calls = 0

    async def validate_development(self, directory, seconds, backend):
        self.calls += 1
        return {"passed": True, "failed_cases": []}


def setup(tmp_path: Path, decision: str, *, hash_override=None):
    trial = tmp_path / "trial"
    trial.mkdir()
    candidate = trial / "candidate.py"
    candidate.write_text("import os\n")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    inspection = tmp_path / "inspection"
    inspection.mkdir()
    (inspection / f"{digest}.review.json").write_text(json.dumps({
        "sha256": hash_override or digest,
        "decision": decision,
        "reviewer": "deterministic screen",
        "notes": "Import outside pure numerical allowlist",
    }))
    return trial, inspection


def test_rejected_candidate_returns_feedback_without_execution(tmp_path):
    trial, inspection = setup(tmp_path, "reject")
    model = DummyModel()
    wrapper = InspectedFeedbackModel(model, inspection)
    report = asyncio.run(wrapper.validate_development(
        trial, None, SimpleNamespace(output_name="candidate.py")
    ))
    assert report["passed"] is False
    assert report["executed"] is False
    assert "Import outside" in report["failed_cases"][0]
    assert model.calls == 0
    assert (trial / "inspection.json").is_file()


def test_approved_candidate_reaches_evaluator(tmp_path):
    trial, inspection = setup(tmp_path, "execute")
    model = DummyModel()
    report = asyncio.run(InspectedFeedbackModel(model, inspection).validate_development(
        trial, None, SimpleNamespace(output_name="candidate.py")
    ))
    assert report["passed"] is True
    assert model.calls == 1


def test_mismatched_review_cannot_execute_or_become_feedback(tmp_path):
    trial, inspection = setup(tmp_path, "execute", hash_override="0" * 64)
    model = DummyModel()
    with pytest.raises(ValueError, match="hash-bound"):
        asyncio.run(InspectedFeedbackModel(model, inspection).validate_development(
            trial, None, SimpleNamespace(output_name="candidate.py")
        ))
    assert model.calls == 0
