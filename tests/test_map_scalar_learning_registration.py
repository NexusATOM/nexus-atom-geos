"""The new prospective transfer registration binds a distinct source."""

from pathlib import Path

from nexus_atom_geos.mapz.map_scalar_learning import registration


def test_map_scalar_registration_is_distinct_and_matched():
    repo = Path(__file__).resolve().parents[1]
    root = repo.parent
    staged = next((repo / "research_artifacts/map-scalar-learning-20261103").glob(
        "*.staged.json"
    ))
    spec = registration(
        study_id="map-scalar-registration-test", staged=staged,
        model="gpt-6-sol", apl_checkout=root / "Stateful-Orchestration",
        apl_demo=root / "nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py",
    )
    assert len(spec["trials"]) == 8
    assert {t["condition"] for t in spec["trials"]} == {
        "baseline", "strategy", "neutral", "negative",
    }
    assert spec["task"]["source_sha256"] != spec["origin_source_sha256"]
    assert spec["task"]["development_sha256"] != spec["task"]["heldout_sha256"]
    assert spec["task"]["development_cases"] == spec["task"]["heldout_cases"] == 48
