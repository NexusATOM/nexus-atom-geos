from nexus_atom_geos.comparison_study import specification
from nexus_atom_geos.research_study import freeze, load


def test_comparison_is_balanced_and_controls_review_compute(tmp_path):
    spec = specification(study_id="comparison-test", model="chosen")
    assert len(spec["trials"]) == 16
    for kernel in ("ppm", "fillz"):
        for repeat in (1, 2):
            block = {
                t["condition"]: t
                for t in spec["trials"]
                if t["kernel"] == kernel and t["repeat"] == repeat
            }
            assert set(block) == {"one-shot", "single-repair", "self-review", "multi-agent"}
            assert block["one-shot"]["candidate_limit"] == 1
            for arm in ("self-review", "multi-agent"):
                assert len(block[arm]["reviewers"]) == 2
                assert block[arm]["candidate_limit"] == 2
    assert all("-fdefault-real-8" in text for text in spec["interfaces"].values())
    assert spec["per_trial_limits"]["wall_seconds"] == 1800
    assert spec["inference"]["timeout_seconds"] == 600
    assert spec["trials"] == specification(study_id="comparison-test", model="chosen")["trials"]
    path = tmp_path / "registration.json"
    freeze(path, spec)
    assert load(path) == spec
