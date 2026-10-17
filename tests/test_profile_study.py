import importlib
import json
from pathlib import Path

import pytest

from nexus_atom_geos.profile_study import specification


def test_profile_study_has_matched_model_budget_and_measured_selection():
    spec = specification(study_id="profile-fixture", model="gpt-6-sol")
    assert spec["schema"] == "atom-ppm-profile-study-v1"
    assert {trial["condition"] for trial in spec["trials"]} == {"single", "combined"}
    assert len({trial["id"] for trial in spec["trials"]}) == 2
    assert spec["per_trial_limits"]["calls"] == 12
    assert spec["optimization"]["minimum_speedup"] == 3.0
    assert spec["optimization"]["max_optimization_attempts"] == 3
    assert "measured baseline profile" in spec["optimization"]["objective"]
    assert "Target at least 3x" in spec["optimization"]["objective"]
    by_condition = {trial["condition"]: trial for trial in spec["trials"]}
    assert "AccelerationAgent" in by_condition["combined"]["objective"]
    assert "RepositoryAgent" in by_condition["single"]["objective"]
    assert spec["optimization"]["heldout_feedback"] is False


def test_profile_study_can_register_a_single_goal_loop_followup():
    spec = specification(study_id="goal-fixture", model="gpt-6-sol", conditions=("combined",))
    assert spec["profile_conditions"] == ["combined"]
    assert [trial["condition"] for trial in spec["trials"]] == ["combined"]
    assert spec["maximum_study_calls"] == 12


@pytest.mark.asyncio
async def test_profile_hook_balances_order_and_reports_conservative_ratio(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/research"))
    driver = importlib.import_module("nooa_trial")
    benchmark = importlib.import_module("benchmark_ppm")
    isolated = importlib.import_module("nexus_atom_geos.ppm.isolated")
    calls = []

    async def fake_evaluate(source, cases, directory, **runtime):
        return {"passed": True, "max_absolute_error": 0.0}

    async def fake_samples(directory, label, candidate, selected, site):
        calls.append(label)
        seconds = 1.0 if label == "baseline" else 0.8
        return {
            "rows": [{"id": case["id"], "resident_seconds": [seconds] * 10} for case in selected]
        }

    monkeypatch.setattr(benchmark, "jax_samples", fake_samples)
    monkeypatch.setattr(isolated, "evaluate", fake_evaluate)

    class Model:
        version = "fixture"
        runtime = {"site_packages": tmp_path}
        _development = json.dumps([])
        _heldout = json.dumps([])

    model = driver.ProfiledPPMModel(Model())
    profile = await model.profile_development(tmp_path / "profile", "baseline source", 60, None)
    assert len(profile["median_seconds_by_case"]) == 8
    measured = await model.benchmark_development(
        tmp_path / "comparison", "baseline source", "optimized source", 60, None
    )
    assert calls == [
        "baseline",
        "baseline",
        "optimized",
        "optimized",
        "baseline",
        "baseline",
        "optimized",
        "optimized",
        "baseline",
    ]
    assert measured["speedup"] == pytest.approx(1.25)
    assert len(measured["run_ratios"]) == 4
