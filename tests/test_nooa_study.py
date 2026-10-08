from nexus_atom_geos.nooa_study import specification
from nexus_atom_geos.research_study import freeze, load


def test_pilot_has_repeats_explicit_model_and_frozen_driver_identity(tmp_path):
    spec = specification(study_id="nooa-test", model="chosen-model")
    assert len(spec["trials"]) == 8
    assert {t["repeat"] for t in spec["trials"]} == {1, 2}
    assert {t["condition"] for t in spec["trials"]} == {"single", "combined"}
    assert spec["inference"]["requested_model"] == "chosen-model"
    assert spec["roles"]["specialist"] == "ValidationAgent.review_translation"
    assert len(spec["role_and_driver_files"]) == 5
    assert spec["kernels"]["ppm"]["heldout_cases"] == 1368
    path = tmp_path / "registered.json"
    freeze(path, spec)
    assert load(path) == spec
