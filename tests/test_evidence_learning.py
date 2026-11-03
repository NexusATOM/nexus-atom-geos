import hashlib
import json

import pytest

from geos_agents.models import LearningProposal
from nexus_atom_geos.evidence_learning import (
    APLEvidenceCuratorAgent,
    approve_lesson,
    bind_guidance_for_run,
    curate_and_stage,
    load_approved_guidance,
    load_staged_guidance_for_study,
    normalize_verified_citations,
    qualify_lesson,
    stage_lesson,
    verified_packet,
)


def proposal():
    return LearningProposal(
        target_role="acceleration",
        guidance="Inspect paired resident-input timings before proposing a revision.",
        evidence_ids=("timing",),
        rationale="The observed run ratios crossed parity.",
        limitations="Small CPU tiles do not establish GEOS-wide performance.",
    )


def test_curator_hash_citations_resolve_only_to_unique_verified_ids(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"ratios":[0.95,1.12]}')
    packet = verified_packet(artifacts, {"timing": "timing.json"})
    candidate = proposal().model_copy(
        update={"evidence_ids": (packet["timing"]["sha256"],)}
    )
    assert normalize_verified_citations(candidate, packet).evidence_ids == ("timing",)
    with pytest.raises(ValueError, match="Unknown or ambiguous"):
        normalize_verified_citations(
            candidate.model_copy(update={"evidence_ids": ("0" * 64,)}), packet
        )
    duplicate = {**packet, "alias": packet["timing"]}
    with pytest.raises(ValueError, match="Unknown or ambiguous"):
        normalize_verified_citations(candidate, duplicate)


def test_hash_bound_lesson_is_opt_in_and_cannot_reference_unseen_evidence(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"ratios":[0.95,1.12]}')
    packet = verified_packet(artifacts, {"timing": "timing.json"})
    assert (
        packet["timing"]["sha256"]
        == hashlib.sha256((artifacts / "timing.json").read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="outside"):
        stage_lesson(
            tmp_path / "lessons", proposal().model_copy(update={"evidence_ids": ("other",)}), packet
        )
    staged = stage_lesson(tmp_path / "lessons", proposal(), packet, origin_source_sha256="a" * 64)
    assert load_staged_guidance_for_study(staged)[:2] == ("acceleration", proposal().guidance)
    role_guidance, binding = bind_guidance_for_run(
        "b" * 64, experimental_staged_path=staged
    )
    assert role_guidance == {"acceleration": proposal().guidance}
    assert binding["status"] == "experimental-unapproved"
    with pytest.raises(ValueError, match="origin source"):
        bind_guidance_for_run("a" * 64, experimental_staged_path=staged)
    assert list(staged.parent.glob("*.approved.json")) == []
    approved = approve_lesson(staged, reviewer="test reviewer", notes="For a future pilot")
    with pytest.raises(ValueError, match="Qualified lesson"):
        load_approved_guidance([approved])
    pairs = []
    for index, source_hash in enumerate(("b" * 64, "c" * 64), 1):
        pair = []
        for condition in ("baseline", "neutral", "guided"):
            receipt = {
                "schema": "atom-geos-lesson-replay-v1",
                "task_id": f"unseen-{index}",
                "source_sha256": source_hash,
                "split_sha256": "d" * 64,
                "policy_sha256": "e" * 64,
                "model_id": "fixed-model",
                "condition": condition,
                "accepted": condition == "guided" or index == 2,
                "model_calls": 2,
                "lesson_id": staged.name.split(".")[0] if condition == "guided" else None,
            }
            path = tmp_path / f"{index}-{condition}.json"
            path.write_text(json.dumps(receipt))
            pair.append(path)
        pairs.append(tuple(pair))
    qualified = qualify_lesson(
        approved, pairs, reviewer="independent reviewer", notes="Paired held-out replay"
    )
    assert load_approved_guidance([qualified]) == {"acceleration": proposal().guidance}
    role_guidance, binding = bind_guidance_for_run(
        "d" * 64, qualified_paths=(qualified,)
    )
    assert role_guidance == {"acceleration": proposal().guidance}
    assert binding["status"] == "qualified"
    record = json.loads(qualified.read_text())
    record["approved"]["record"]["proposal"]["guidance"] = "Unreviewed instruction"
    qualified.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_approved_guidance([qualified])


def test_lesson_replay_rejects_regression_and_origin_reuse(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"speedup":1.1}')
    staged = stage_lesson(
        tmp_path / "lessons",
        proposal(),
        verified_packet(artifacts, {"timing": "timing.json"}),
        origin_source_sha256="a" * 64,
    )
    approved = approve_lesson(staged, reviewer="reviewer", notes="Provisional")
    pairs = []
    for index, digest in enumerate(("b" * 64, "c" * 64), 1):
        pair = []
        for condition in ("baseline", "neutral", "guided"):
            receipt = {
                "schema": "atom-geos-lesson-replay-v1",
                "task_id": f"task-{index}",
                "source_sha256": digest,
                "split_sha256": "d" * 64,
                "policy_sha256": "e" * 64,
                "model_id": "same-model",
                "condition": condition,
                "accepted": condition != "guided",
                "model_calls": 1,
                "lesson_id": staged.name.split(".")[0] if condition == "guided" else None,
            }
            path = tmp_path / f"{index}-{condition}.json"
            path.write_text(json.dumps(receipt))
            pair.append(path)
        pairs.append(tuple(pair))
    with pytest.raises(ValueError, match="regressed"):
        qualify_lesson(approved, pairs, reviewer="reviewer", notes="Test")
    first = json.loads(pairs[0][0].read_text())
    first["source_sha256"] = "a" * 64
    pairs[0][0].write_text(json.dumps(first))
    for path in pairs[0][1:]:
        receipt = json.loads(path.read_text())
        receipt["source_sha256"] = "a" * 64
        path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="differ from the lesson origin"):
        qualify_lesson(approved, pairs, reviewer="reviewer", notes="Test")


def test_call_efficiency_qualification_requires_accepted_pairs_and_actual_savings(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"speedup":1.1}')
    staged = stage_lesson(
        tmp_path / "lessons",
        proposal(),
        verified_packet(artifacts, {"timing": "timing.json"}),
        origin_source_sha256="a" * 64,
    )
    approved = approve_lesson(staged, reviewer="reviewer", notes="Replay hypothesis")
    pairs = []
    for index, source_hash in enumerate(("b" * 64, "c" * 64), 1):
        pair = []
        for condition, calls in (("baseline", 4), ("neutral", 4), ("guided", 3)):
            path = tmp_path / f"{index}-{condition}.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": "atom-geos-lesson-replay-v1",
                        "task_id": f"unseen-{index}",
                        "source_sha256": source_hash,
                        "split_sha256": "d" * 64,
                        "policy_sha256": "e" * 64,
                        "model_id": "fixed-model",
                        "condition": condition,
                        "accepted": True,
                        "model_calls": calls,
                        "lesson_id": staged.name.split(".")[0] if condition == "guided" else None,
                    }
                )
            )
            pair.append(path)
        pairs.append(tuple(pair))
    qualified = qualify_lesson(
        approved,
        pairs,
        reviewer="replay reviewer",
        notes="Both tasks accepted with fewer calls",
        improvement_metric="model_calls",
    )
    assert load_approved_guidance([qualified]) == {"acceleration": proposal().guidance}
    regressed = json.loads(pairs[0][2].read_text())
    regressed["model_calls"] = 5
    pairs[0][2].write_text(json.dumps(regressed))
    with pytest.raises(ValueError, match="increased model calls"):
        qualify_lesson(
            approved,
            pairs,
            reviewer="replay reviewer",
            notes="Regressive control",
            improvement_metric="model_calls",
        )


@pytest.mark.parametrize("metric", ["acceptance", "model_calls"])
def test_neutral_control_tie_cannot_qualify_a_lesson(tmp_path, metric):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "evidence.json").write_text('{"verified":true}')
    staged = stage_lesson(
        tmp_path / "lessons",
        proposal().model_copy(update={"evidence_ids": ("evidence",)}),
        verified_packet(artifacts, {"evidence": "evidence.json"}),
        origin_source_sha256="a" * 64,
    )
    approved = approve_lesson(staged, reviewer="reviewer", notes="Test neutral comparator")
    triples = []
    for index, digest in enumerate(("b" * 64, "c" * 64), 1):
        paths = []
        for condition in ("baseline", "neutral", "guided"):
            receipt = {
                "schema": "atom-geos-lesson-replay-v1", "task_id": f"task-{index}",
                "source_sha256": digest, "split_sha256": "d" * 64,
                "policy_sha256": "e" * 64, "model_id": "same-model",
                "condition": condition,
                "accepted": metric == "model_calls" or condition != "baseline",
                "model_calls": 4 if condition == "baseline" else 3,
                "lesson_id": staged.name.split(".")[0] if condition == "guided" else None,
            }
            path = tmp_path / f"{index}-{condition}.json"
            path.write_text(json.dumps(receipt))
            paths.append(path)
        triples.append(tuple(paths))
    with pytest.raises(ValueError, match="both controls"):
        qualify_lesson(
            approved, triples, reviewer="reviewer", notes="Neutral tie",
            improvement_metric=metric,
        )


@pytest.mark.asyncio
async def test_curator_receives_verified_completed_artifact_and_stages_only(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"speedup":0.99}')

    class ScriptedCurator:
        async def propose_lesson(self, request):
            assert request["evidence"]["timing"]["sha256"]
            return proposal()

    staged = await curate_and_stage(
        ScriptedCurator(), artifacts, {"timing": "timing.json"}, tmp_path / "lessons"
    )
    assert staged.exists()
    assert list(staged.parent.glob("*.approved.json")) == []


@pytest.mark.asyncio
async def test_nooa_curator_returns_typed_proposal(tmp_path, monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from nooa.unifiedllm import FakeLLMClient

    from geos_agents.agents import EvidenceCuratorAgent

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"speedup":0.99}')
    client = FakeLLMClient.with_code_responses([proposal().model_dump_json()])
    staged = await curate_and_stage(
        EvidenceCuratorAgent(llm=client),
        artifacts,
        {"timing": "timing.json"},
        tmp_path / "lessons",
    )
    assert staged.exists() and client.call_count == 1


@pytest.mark.asyncio
async def test_apl_curator_requires_terminal_translation_and_only_stages(tmp_path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "timing.json").write_text('{"speedup":0.99}')

    class State:
        translation_results = {}
        curation_results = {}

    class ScriptedCurator:
        async def propose_lesson(self, request):
            assert set(request["evidence"]) == {"timing"}
            return proposal()

    state = State()
    curator = APLEvidenceCuratorAgent(
        state, ScriptedCurator(), tmp_path / "lessons", {"timing": "timing.json"}
    )
    with pytest.raises(ValueError, match="completed translation"):
        await curator.run("ppm")
    state.translation_results["ppm"] = {
        "receipt": {"execution_status": "running"},
        "artifact_root": str(artifacts),
    }
    with pytest.raises(ValueError, match="terminal"):
        await curator.run("ppm")
    state.translation_results["ppm"]["receipt"]["execution_status"] = "completed"
    await curator.run("ppm")
    assert state.curation_results["ppm"]["status"] == "staged_unapproved"
    assert list((tmp_path / "lessons").glob("*.staged.json"))
    assert not list((tmp_path / "lessons").glob("*.approved.json"))


@pytest.mark.asyncio
async def test_apl_curator_can_learn_from_recorded_failure_without_success_artifacts(tmp_path):
    artifacts = tmp_path / "artifacts"
    (artifacts / "development-1").mkdir(parents=True)
    (artifacts / "development-1/validation.json").write_text('{"passed":false}')

    class State:
        translation_results = {
            "ppm": {
                "receipt": {"execution_status": "failed"},
                "artifact_root": str(artifacts),
            }
        }
        curation_results = {}

    class ScriptedCurator:
        async def propose_lesson(self, request):
            assert set(request["evidence"]) == {"development_1"}
            return LearningProposal(
                target_role="generate",
                guidance="Check source precision and compiler flags.",
                evidence_ids=("development_1",),
                rationale="The candidate failed numerical validation.",
                limitations="A failed development case does not prove a general rule.",
            )

    curator = APLEvidenceCuratorAgent(
        State(),
        ScriptedCurator(),
        tmp_path / "lessons",
        {"optimization": "optimization.json"},
        failure_evidence_files={
            "development_1": "development-1/validation.json",
            "development_2": "development-2/validation.json",
        },
    )
    await curator.run("ppm")
    assert State.curation_results["ppm"]["evidence_ids"] == ["development_1"]
