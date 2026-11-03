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


@pytest.mark.asyncio
async def test_role_guidance_is_hashed_in_handoff_without_exposing_text(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from nooa.unifiedllm import FakeLLMClient

    lesson = "Trace ordered updates before translating the source."
    client = FakeLLMClient.with_code_responses(['{"source":"bounded result"}'])
    await GEOSTranslationRuntime(client).execute(
        Task(capability="translation.generate"),
        AgentContext(
            objective="Translate",
            directory=tmp_path,
            evidence={"source": "source", "curated_role_guidance": lesson},
        ),
        [],
    )
    record = HandoffLog(tmp_path / "handoffs.jsonl").verify()[0]
    assert record["role_guidance_sha256"] == hashlib.sha256(lesson.encode()).hexdigest()
    assert lesson not in (tmp_path / "handoffs.jsonl").read_text()


@pytest.mark.asyncio
async def test_api_transport_reaches_geos_role_with_physical_budget(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from nexus_atom_agents import APIRuntime, BudgetedRuntime, CallLedger
    from nexus_atom_agents.nooa_codex import TransportNOOAClient

    monkeypatch.setenv("ATOM_MODEL_API_KEY", "test-only-key")
    requests = []

    async def completion(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        content=json.dumps({"source": "def compute(): return 1"}), tool_calls=None
                    ),
                )
            ],
            usage=SimpleNamespace(total_tokens=12),
        )

    api = APIRuntime(model="openai/custom-test", completion=completion)
    ledger = CallLedger(tmp_path / "physical.sqlite", max_calls=1, configuration=api.configuration)
    client = TransportNOOAClient(
        "openai/custom-test", directory=tmp_path, transport=BudgetedRuntime(api, ledger)
    )
    result = await GEOSTranslationRuntime(client).execute(
        Task(capability="translation.generate"),
        AgentContext(
            objective="Translate",
            directory=tmp_path,
            evidence={"source": "subroutine example_source", "interface": "compute"},
        ),
        [],
    )
    assert result.proposal == {"source": "def compute(): return 1"}
    assert result.usage.tokens == 12
    assert ledger.snapshot()["consumed_calls"] == 1
    assert "example_source" in requests[0]["messages"][0]["content"]
    assert "test-only-key" not in json.dumps(ledger.snapshot())
