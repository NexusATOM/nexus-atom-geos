import importlib
import json
from pathlib import Path

import pytest

from nexus_atom_geos.ppm.scaling import cases
from nexus_atom_geos.scale_study import SEED_SHA256, specification


def test_scale_registration_keeps_original_goal_and_pins_seed():
    spec = specification(study_id="scale-fixture", model="gpt-6-sol")
    assert spec["schema"] == "atom-ppm-scale-study-v1"
    assert spec["seed_candidate"]["sha256"] == SEED_SHA256
    assert spec["optimization"]["minimum_speedup"] == 3.0
    assert spec["optimization"]["max_optimization_attempts"] == 5
    assert spec["per_trial_limits"]["calls"] == 7
    assert len(list(cases())) == 8
    assert {case["id"].split("-")[0] for case in cases()} == {"256x64", "512x128"}


@pytest.mark.asyncio
async def test_scale_gate_exposes_each_resolution_and_uses_the_worst(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/research"))
    driver = importlib.import_module("nooa_trial")
    benchmark = importlib.import_module("benchmark_ppm")
    isolated = importlib.import_module("nexus_atom_geos.ppm.isolated")

    async def fake_evaluate(source, selected, directory, **runtime):
        assert runtime["max_output_bytes"] == 64_000_000
        return {"passed": True, "max_absolute_error": 0.0}

    async def fake_samples(directory, label, candidate, selected, site):
        return {
            "rows": [
                {
                    "id": case["id"],
                    "resident_seconds": [
                        1.0
                        if label == "baseline"
                        else (0.25 if case["id"].startswith("256x64-") else 0.5)
                    ]
                    * 10,
                }
                for case in selected
            ]
        }

    monkeypatch.setattr(benchmark, "jax_samples", fake_samples)
    monkeypatch.setattr(isolated, "evaluate", fake_evaluate)

    class Model:
        version = "fixture"
        runtime = {"site_packages": tmp_path}
        _development = json.dumps([])
        _heldout = json.dumps([])

    model = driver.ProfiledPPMModel(Model(), scale=True)
    measured = await model.benchmark_development(
        tmp_path / "comparison", "baseline source", "optimized source", 60, None
    )
    assert measured["speedup_by_resolution"] == {"256x64": 4.0, "512x128": 2.0}
    assert measured["speedup"] == 2.0
