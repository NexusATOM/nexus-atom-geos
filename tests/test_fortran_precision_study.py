from nexus_atom_geos.fortran_precision_study import specification


def test_precision_followup_is_from_source_and_records_prior_failure():
    spec = specification(study_id="precision-fixture", model="gpt-6-sol")
    assert spec["schema"] == "atom-ppm-fresh-fortran-precision-v1"
    assert "seed_candidate" not in spec
    assert "-fdefault-real-8" in spec["trials"][0]["objective"]
    assert spec["curation"]["failure_evidence_ids"] == ["development_1", "development_2"]


def test_api_registration_pins_provider_without_credentials(monkeypatch):
    import json

    monkeypatch.setenv("MY_KEY", "secret-not-in-registration")
    config = dict(
        model="openai/custom", api_key_env="MY_KEY", api_base="https://gateway.example/v1"
    )
    spec = specification(study_id="api-fixture", model="openai/custom", api=config)
    assert spec["inference"]["api"] == config
    assert spec["inference"]["runtime"] == "nooa-with-api"
    assert "cli_version" not in spec["inference"]
    assert "nexus_atom_agents.api" in spec["platform_files"]
    assert "nexus_atom_hpc.sandbox" in spec["platform_files"]
    assert "secret-not-in-registration" not in json.dumps(spec)
    assert spec == specification(study_id="api-fixture", model="openai/custom", api=config)
