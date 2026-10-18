"""The pixel quest keeps the verified workflow and explicit role distinctions."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pixel_quest_exports_full_persistent_cast(tmp_path):
    output = tmp_path / "quest.html"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples/ppm/mission_quest.py"),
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
    assert "Stateful Orchestrator" in html
    assert "INDEPENDENT TOOL" in html
    assert "Future benefit" not in html
    assert "later benefit has not yet been demonstrated" in html
    assert '"physical_inference_calls": 7' in html
    assert "import jax" not in html
