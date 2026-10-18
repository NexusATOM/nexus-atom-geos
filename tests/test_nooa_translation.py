import pytest
from nexus_atom_agents import AgentContext
from nexus_atom_core import Task

from nexus_atom_geos.handoffs import HandoffLog
from nexus_atom_geos.nooa_translation import GEOSTranslationRuntime


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,key",
    [
        ("generate", "source"),
        ("revise", "source"),
        ("specialist", "review"),
        ("self_review", "review"),
        ("self_review_second", "review"),
        ("adversarial", "review"),
        ("acceleration", "source"),
        ("performance", "review"),
    ],
)
async def test_named_translation_roles_with_injected_nooa_client(tmp_path, monkeypatch, role, key):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import json

    from nooa.unifiedllm import FakeLLMClient

    client = FakeLLMClient.with_code_responses([json.dumps({key: "bounded result"})])
    result = await GEOSTranslationRuntime(client).execute(
        Task(capability=f"translation.{role}"),
        AgentContext(
            objective="Translate",
            directory=tmp_path,
            evidence={"source": "source", "interface": "interface"},
        ),
        [],
    )
    assert result.proposal == {key: "bounded result"}
    assert client.call_count == 1
    assert result.runtime == "nooa"
    assert "not executed validation" in result.rationale
    records = HandoffLog(tmp_path / "handoffs.jsonl").verify()
    assert len(records) == 1
    assert records[0]["agent"] in result.rationale
    assert records[0]["status"] == "completed"
    assert records[0]["output_sha256"]
    assert "bounded result" not in (tmp_path / "handoffs.jsonl").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("role,key", [("acceleration", "source"), ("performance", "review")])
async def test_generalist_control_routes_both_roles_to_repository_agent(
    tmp_path, monkeypatch, role, key
):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import json

    from nooa.unifiedllm import FakeLLMClient

    client = FakeLLMClient.with_code_responses([json.dumps({key: "bounded result"})])
    result = await GEOSTranslationRuntime(client, generalist_optimization=True).execute(
        Task(capability=f"translation.{role}"),
        AgentContext(objective="Compare", directory=tmp_path),
        [],
    )
    assert "RepositoryAgent" in result.rationale
    assert result.proposal[key] == "bounded result"


@pytest.mark.asyncio
async def test_typed_failure_is_not_silently_corrected(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from nooa.unifiedllm import FakeLLMClient

    client = FakeLLMClient.with_code_responses(['{"review":["wrong shape"]}'])
    with pytest.raises(Exception, match="validation failed"):
        await GEOSTranslationRuntime(client).execute(
            Task(capability="translation.adversarial"),
            AgentContext(objective="Review", directory=tmp_path),
            [],
        )
    assert client.call_count == 1
    assert HandoffLog(tmp_path / "handoffs.jsonl").verify()[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_native_handoffs_chain_and_forward_to_apl_sink(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from nooa.unifiedllm import FakeLLMClient

    client = FakeLLMClient.with_code_responses(['{"source":"one"}', '{"review":"two"}'])
    delivered = []
    runtime = GEOSTranslationRuntime(client, handoff_sink=delivered.append)
    for role in ("generate", "specialist"):
        await runtime.execute(
            Task(capability=f"translation.{role}"),
            AgentContext(objective="Translate", directory=tmp_path, evidence={"source": "secret"}),
            [],
        )
    records = HandoffLog(tmp_path / "handoffs.jsonl").verify()
    assert delivered == records
    assert records[1]["previous_event_sha256"] == records[0]["event_sha256"]
    assert "secret" not in (tmp_path / "handoffs.jsonl").read_text()
    path = tmp_path / "handoffs.jsonl"
    changed = path.read_text().replace('"agent":"ValidationAgent"', '"agent":"RepositoryAgent"')
    path.write_text(changed)
    with pytest.raises(ValueError, match="hash chain"):
        HandoffLog(path).verify()
