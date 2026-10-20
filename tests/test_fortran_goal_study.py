import hashlib
import importlib
import json
from pathlib import Path

import pytest

from nexus_atom_geos.fortran_goal_study import specification
from nexus_atom_geos.handoffs import digest
from nexus_atom_geos.ppm.semantics import contract, for_agent


def test_registration_accepts_explicit_platform_checkout(tmp_path):
    from nexus_atom_geos.fortran_precision_study import specification as precision_specification

    # The collaborator's checkout need not have the original developer's name.
    demo = tmp_path / "renamed-platform" / "apl_demo.py"
    demo.parent.mkdir()
    demo.write_text("# distinct dispatch source\n")
    expected = hashlib.sha256(demo.read_bytes()).hexdigest()
    for factory in (specification, precision_specification):
        spec = factory(study_id="handoff-fixture", model="fixture", apl_demo=demo)
        assert spec["apl_dispatch_sha256"] == expected
    with pytest.raises(ValueError, match="apl_demo"):
        specification(study_id="missing-fixture", model="fixture", apl_demo=tmp_path / "missing")


def test_fresh_fortran_goal_registers_translation_and_curator_without_seed():
    spec = specification(study_id="fresh-fixture", model="gpt-6-sol")
    assert spec["schema"] == "atom-ppm-fresh-fortran-goal-v1"
    assert "seed_candidate" not in spec
    assert spec["per_trial_limits"]["candidates"] == 2
    assert spec["optimization"]["minimum_speedup"] == 1.01
    assert spec["curation"]["enabled"] is True
    assert spec["trials"][0]["reviewers"] == ["specialist", "adversarial"]
    assert "from scratch" in spec["trials"][0]["objective"]
    assert spec["semantic_contract_sha256"] == digest(contract())


def test_ppm_semantics_are_cited_and_reject_unpinned_source():
    value = contract()
    text = for_agent(value)
    assert len(value["facts"]) == 9
    assert "xppm.input_layout" in text and "yppm.boundary_branch" in text
    assert "-fdefault-real-8" in text
    assert all(fact["line"] > 0 for fact in value["facts"])
    with pytest.raises(ValueError, match="pinned"):
        contract("not tp_core")


@pytest.mark.asyncio
async def test_fortran_gate_uses_worst_primary_case_and_reports_smaller_cases(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples/research"))
    driver = importlib.import_module("nooa_trial")
    benchmark = importlib.import_module("benchmark_ppm")

    def fake_fortran(directory, selected):
        directory.mkdir()
        return (
            [{"id": case["id"], "resident_seconds": [2.0] * 10} for case in selected],
            {"float32": ["gfortran", "-O3"]},
        )

    monkeypatch.setattr(benchmark, "fortran_samples", fake_fortran)

    class Model:
        version = "fixture"
        runtime = {"site_packages": tmp_path}
        _development = json.dumps([])
        _heldout = json.dumps([])

    model = driver.FortranTargetPPMModel(Model())

    async def numerical(directory, source, seconds):
        return {"passed": True}

    async def samples(directory, label, source):
        return {
            case["id"]: 1.0 if case["id"].startswith("512x128-") else 4.0 for case in model.cases
        }

    monkeypatch.setattr(model, "_numerical_check", numerical)
    monkeypatch.setattr(model, "_samples", samples)
    profile = await model.profile_development(tmp_path / "profile", "fresh module", 60, None)
    assert profile["baseline_target"]["speedup"] == 2.0
    blocks = profile["fortran_jax_comparison"]["blocks"]
    assert len(blocks) == 4
    assert {block["order"] for block in blocks} == {("fortran", "jax"), ("jax", "fortran")}
    assert all(
        min(
            value
            for case_id, value in block["jax_speedup_vs_fortran_by_case"].items()
            if case_id.startswith("256x64-")
        )
        == 0.5
        for block in blocks
    )
