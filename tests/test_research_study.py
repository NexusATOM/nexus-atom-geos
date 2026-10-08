import json

import pytest

from nexus_atom_geos.research_study import freeze, load, specification


def test_registration_matches_conditions_and_preserves_unrun_status(tmp_path):
    spec = specification(study_id="offline-test", ppm_pilot=True)
    assert len(spec["trials"]) == 8
    assert spec["maximum_study_calls"] == 64
    assert spec["status"] == "registered-not-executed"
    assert spec["per_trial_limits"]["hard_token_limit"] is None
    assert spec["kernels"]["ppm"]["development_cases"] == 16
    assert spec["kernels"]["fillz"]["heldout_cases"] == 14
    assert len({trial["id"] for trial in spec["trials"]}) == 8
    path = tmp_path / "manifest.json"
    freeze(path, spec)
    assert load(path) == spec
    with pytest.raises(FileExistsError):
        freeze(path, spec)
    data = json.loads(path.read_text())
    data["specification"]["inference"]["requested_model"] = "changed-after-results"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        load(path)


@pytest.mark.parametrize("repeats", [True, 0, -1, 11, 1.5])
def test_invalid_repeat_counts(repeats):
    with pytest.raises(ValueError):
        specification(study_id="invalid", repeats=repeats)
