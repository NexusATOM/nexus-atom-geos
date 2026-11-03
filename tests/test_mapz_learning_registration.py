from pathlib import Path

from nexus_atom_geos.mapz.learning import registration


def test_vertical_profile_transfer_registration_is_source_distinct():
    repo = Path(__file__).resolve().parents[1]
    root = repo.parent
    staged = next((repo / "research_artifacts/learning-transfer-20261103").glob("*.staged.json"))
    spec = registration(
        study_id="mapz-registration-test", staged=staged, model="gpt-6-sol",
        apl_checkout=root / "Stateful-Orchestration",
        apl_demo=root / "nexus-atom/packages/nexus-atom-controller/examples/translation/apl_demo.py",
    )
    assert len(spec["trials"]) == 16
    assert {t["condition"] for t in spec["trials"]} == {
        "baseline", "strategy", "neutral", "negative",
    }
    assert all(t["source_sha256"] != spec["origin_source_sha256"] for t in spec["tasks"].values())
    assert len({t["routine_sha256"] for t in spec["tasks"].values()}) == 2
    assert spec["per_trial_limits"]["max_output_tokens"] == 16384
