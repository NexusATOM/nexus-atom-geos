"""Prevent missing trials and altered exports from becoming positive findings."""

import importlib.util
import json
from pathlib import Path

import pytest

from nexus_atom_geos.comparison_study import specification
from nexus_atom_geos.ppm.study import fingerprint
from nexus_atom_geos.research_study import freeze

module_spec = importlib.util.spec_from_file_location(
    "comparison_analysis", Path(__file__).parents[1] / "examples/research/analyze_comparison.py"
)
module = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(module)


def test_missing_trials_are_not_failures_or_successes(tmp_path):
    spec = specification(study_id="analysis-test", model="fixture")
    manifest = tmp_path / "registration.json"
    freeze(manifest, spec)
    result = module.analyze(manifest, tmp_path / "exports")
    assert all(r["accepted"] is None for r in result["trials"])
    assert all(g["completed"] == 0 for g in result["groups"].values())
    assert result["primary"]["completed_pairs"] == 0


def test_altered_export_is_rejected(tmp_path):
    spec = specification(study_id="analysis-test", model="fixture")
    manifest = tmp_path / "registration.json"
    freeze(manifest, spec)
    trial = spec["trials"][0]
    root = tmp_path / "exports" / trial["id"]
    root.mkdir(parents=True)
    (root / "candidate.py").write_text("changed bytes")
    (root / "summary.json").write_text(
        json.dumps(
            dict(
                registration_sha256=fingerprint(spec),
                trial=trial,
                artifact_sha256={"candidate.py": "0" * 64},
            )
        )
    )
    with pytest.raises(AssertionError):
        module.analyze(manifest, tmp_path / "exports")


@pytest.mark.parametrize(
    "error,candidate_frame,outcome",
    [
        (
            "TimeoutError: Candidate inspection was not recorded within 120 seconds",
            False,
            "supervision_timeout",
        ),
        ("SandboxExecutionError: incompatible shapes", True, "candidate_execution_failure"),
        ("SandboxExecutionError: sandbox setup failed", False, "execution_or_transport_failure"),
    ],
)
def test_operational_failures_are_not_numerical_rejections(
    tmp_path, error, candidate_frame, outcome
):
    spec = specification(study_id="analysis-test", model="fixture")
    manifest = tmp_path / "registration.json"
    freeze(manifest, spec)
    trial = spec["trials"][0]
    root = tmp_path / "exports" / trial["id"]
    root.mkdir(parents=True)
    (root / "summary.json").write_text(
        json.dumps(
            dict(
                registration_sha256=fingerprint(spec),
                trial=trial,
                artifact_sha256={},
                accepted=False,
                status="terminal",
                consumed_calls=1,
                reported_tokens=100,
                error=error,
                diagnostic_candidate_frame_present=candidate_frame,
            )
        )
    )
    report = module.analyze(manifest, tmp_path / "exports")
    assert report["trials"][0]["outcome"] == outcome
    assert report["groups"][trial["condition"]]["outcomes"] == {outcome: 1}
    assert report["groups"][trial["condition"]]["accepted"] == 0
