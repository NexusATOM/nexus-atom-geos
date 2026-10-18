"""The film must credit the recorded specialist roles without embedding code."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_cinematic_story_preserves_agent_titles_and_evidence_scope(tmp_path):
    output = tmp_path / "mission-story.html"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/ppm/mission_story.py"),
            "--handoffs",
            str(ROOT / "docs/ppm-fresh-fortran-precision-20261017c-handoffs.json"),
            "--html",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    html = output.read_text()
    for role in (
        "Repository Agent",
        "Validation Agent",
        "Adversarial Agent",
        "Performance Agent",
        "Acceleration Agent",
        "Evidence Curator Agent",
    ):
        assert role in html
    assert "Independent Tool" in html
    assert "Future benefit remains to be demonstrated" in html
    assert '"physical_inference_calls": 7' in html
    assert "import jax" not in html
