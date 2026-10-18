"""The presentation viewer must preserve the recorded agent attribution."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "examples/ppm/mission_control.py"
SPEC = importlib.util.spec_from_file_location("mission_control", MODULE)
viewer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(viewer)
HANDOFFS = ROOT / "docs/ppm-fresh-fortran-precision-20261017c-handoffs.json"


def test_mission_control_preserves_agent_methods_and_staged_lesson():
    data = viewer.load_handoffs(HANDOFFS)
    assert len(data["events"]) == 14
    assert [
        event["executor"]["method"]
        for event in data["events"]
        if event["worker"] == "EvidenceCuratorAgent"
    ] == ["EvidenceCuratorAgent.propose_lesson"]
    page = viewer.page(data)
    assert "NASA EARTH MODELING NEXUS" in page
    assert "EvidenceCuratorAgent.propose_lesson" in page
    assert "A staged EvidenceCuratorAgent lesson is not an approved update" in page
    assert 'id="walker-layer"' in page
    assert "Passing recorded evidence" in page
    assert "import jax" not in page


def test_mission_control_rejects_inconsistent_executor(tmp_path):
    data = json.loads(HANDOFFS.read_text())
    data["events"][1]["executor"]["name"] = "ValidationAgent"
    tampered = tmp_path / "handoffs.json"
    tampered.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="executor disagrees"):
        viewer.load_handoffs(tampered)
