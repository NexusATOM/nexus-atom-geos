from nexus_atom_geos.fortran_precision_study import specification


def test_precision_followup_is_from_source_and_records_prior_failure():
    spec = specification(study_id="precision-fixture", model="gpt-6-sol")
    assert spec["schema"] == "atom-ppm-fresh-fortran-precision-v1"
    assert "seed_candidate" not in spec
    assert "-fdefault-real-8" in spec["trials"][0]["objective"]
    assert spec["curation"]["failure_evidence_ids"] == ["development_1", "development_2"]
