"""The prospective multi-tracer protocol binds source, splits and controls."""

from pathlib import Path

from nexus_atom_geos.mapz.mapn_tracer_learning import registration


def test_mapn_tracer_registration_is_distinct_and_matched():
    repo = Path(__file__).resolve().parents[1]
    root = repo.parent
    staged = next((repo / "research_artifacts/mapn-tracer-learning-20261103").glob(
        "*.staged.json"
    ))
    spec = registration(
        study_id="mapn-tracer-registration-test", staged=staged,
        model="gpt-6-sol", apl_checkout=root / "Stateful-Orchestration",
        apl_demo=root / "nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py",
    )
    assert len(spec["trials"]) == 12
    assert spec["maximum_study_calls"] == 144
    assert spec["task"]["source_sha256"] != spec["origin_source_sha256"]
    assert spec["task"]["development_sha256"] != spec["task"]["heldout_sha256"]
    assert spec["task"]["development_cases"] == spec["task"]["heldout_cases"] == 48
    assert len(spec["task"]["fillz_upstream_file_sha256"]) == 64
    assert spec["candidate_execution_limits"]["cpu_seconds"] == 1800
    assert spec["candidate_execution_limits"]["wall_seconds"] == 3600
    assert len(spec["excluded_pilot_sha256"]) == 64
    assert len(spec["candidate_limit_preflight_sha256"]) == 64
    for repeat in (1, 2, 3):
        assert {trial["condition"] for trial in spec["trials"]
                if trial["repeat"] == repeat} == {
            "baseline", "strategy", "neutral", "negative",
        }
