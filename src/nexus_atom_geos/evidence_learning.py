"""Audited, opt-in lessons for later GEOS translation agent runs.

The curator proposes guidance; it never rewrites agent code or changes the
current trial. A reviewer must approve a hash-bound lesson before a later
backend can load it as advisory context.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from geos_agents.models import LearningProposal


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def verified_packet(root: Path, files: dict[str, str]) -> dict:
    """Bind public, completed artifact IDs to bytes before asking for a lesson."""
    root = root.resolve(strict=True)
    if not files:
        raise ValueError("At least one completed evidence file is required")
    packet = {}
    for evidence_id, relative in files.items():
        if not evidence_id or evidence_id in packet:
            raise ValueError("Evidence IDs must be unique and nonempty")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Evidence must be a file inside the completed artifact root")
        data = path.read_bytes()
        if len(data) > 1_000_000:
            raise ValueError("Evidence file exceeds the curator's bound")
        packet[evidence_id] = {
            "path": relative,
            "sha256": hashlib.sha256(data).hexdigest(),
            "text": data.decode("utf-8"),
        }
    return packet


def stage_lesson(
    directory: Path,
    proposal: LearningProposal,
    packet: dict,
    *,
    origin_source_sha256: str | None = None,
    lesson_kind: str = "rule",
) -> Path:
    proposal = LearningProposal.model_validate(proposal)
    if not set(proposal.evidence_ids) <= set(packet):
        raise ValueError("The lesson cites evidence outside the verified packet")
    if origin_source_sha256 is not None and (
        len(origin_source_sha256) != 64
        or any(char not in "0123456789abcdef" for char in origin_source_sha256)
    ):
        raise ValueError("Origin source SHA-256 is invalid")
    if lesson_kind not in {"rule", "strategy"}:
        raise ValueError("Unknown lesson kind")
    record = {
        "schema": "atom-geos-learning-v1",
        "lesson_kind": lesson_kind,
        "proposal": proposal.model_dump(mode="json"),
        "origin_source_sha256": origin_source_sha256,
        "evidence": {
            evidence_id: {
                "path": packet[evidence_id]["path"],
                "sha256": packet[evidence_id]["sha256"],
            }
            for evidence_id in proposal.evidence_ids
        },
    }
    identifier = _sha(record)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{identifier}.staged.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False))
    return path


def normalize_verified_citations(proposal: LearningProposal, packet: dict) -> LearningProposal:
    """Resolve a curator's file-hash citations to packet IDs without guesswork.

    NOOA sometimes copies the displayed SHA-256 rather than the adjacent short
    evidence ID. A hash can be resolved only when exactly one verified packet
    entry has those bytes. Unknown or ambiguous citations remain invalid.
    """
    proposal = LearningProposal.model_validate(proposal)
    hash_ids = {}
    for evidence_id, item in packet.items():
        hash_ids.setdefault(item["sha256"], []).append(evidence_id)
    resolved = []
    for citation in proposal.evidence_ids:
        if citation in packet:
            resolved.append(citation)
        elif len(hash_ids.get(citation, ())) == 1:
            resolved.append(hash_ids[citation][0])
        else:
            raise ValueError(f"Unknown or ambiguous evidence citation: {citation}")
    return proposal.model_copy(update={"evidence_ids": tuple(resolved)})


def approve_lesson(staged: Path, *, reviewer: str, notes: str) -> Path:
    if not reviewer.strip() or not notes.strip():
        raise ValueError("A named reviewer and reason are required")
    record = json.loads(staged.read_text())
    if staged.name != f"{_sha(record)}.staged.json":
        raise ValueError("Staged lesson hash mismatch")
    LearningProposal.model_validate(record["proposal"])
    approved = {"record": record, "reviewer": reviewer.strip(), "notes": notes.strip()}
    destination = staged.with_name(f"{_sha(record)}.approved.json")
    destination.write_text(json.dumps(approved, indent=2, allow_nan=False))
    return destination


def load_staged_guidance_for_study(path: Path) -> tuple[str, str, str]:
    """Return a staged lesson for a controlled replay, never for promotion.

    The caller must label this as experimental and retain the staged file.  A
    staged lesson has evidence provenance but has *not* passed human approval
    or cross-task qualification.
    """
    record = json.loads(path.read_text())
    if path.name != f"{_sha(record)}.staged.json" or record.get("schema") != "atom-geos-learning-v1":
        raise ValueError("Staged lesson hash or schema mismatch")
    proposal = LearningProposal.model_validate(record["proposal"])
    if not record.get("origin_source_sha256"):
        raise ValueError("Transfer study needs the lesson's origin source hash")
    if set(proposal.evidence_ids) != set(record.get("evidence", {})):
        raise ValueError("Staged lesson evidence does not match its citations")
    return proposal.target_role, proposal.guidance, _sha(record)


def qualify_lesson(
    approved_path: Path,
    replay_pairs: list[tuple[Path, Path, Path]],
    *,
    reviewer: str,
    notes: str,
    max_extra_calls: int = 2,
    improvement_metric: str = "acceptance",
) -> Path:
    """Require paired, comparable replay receipts before future activation.

    The receipts are externally executed evaluation summaries. This gate checks
    their identity, policy, outcomes and hashes; it does not run model calls or
    turn an operator-chosen evaluation set into independent scientific evidence.
    """
    if not reviewer.strip() or not notes.strip():
        raise ValueError("A named replay reviewer and reason are required")
    if type(max_extra_calls) is not int or max_extra_calls < 0:
        raise ValueError("max_extra_calls must be a nonnegative integer")
    if improvement_metric not in {"acceptance", "model_calls"}:
        raise ValueError("Unknown replay improvement metric")
    if len(replay_pairs) < 2:
        raise ValueError("At least two matched replay tasks are required")
    approved = json.loads(approved_path.read_text())
    record = approved["record"]
    if approved_path.name != f"{_sha(record)}.approved.json":
        raise ValueError("Approved lesson hash mismatch")
    if not approved.get("reviewer") or not approved.get("notes"):
        raise ValueError("Missing original lesson approval")
    proposal = LearningProposal.model_validate(record["proposal"])
    origin_source_sha256 = record.get("origin_source_sha256")
    if not origin_source_sha256:
        raise ValueError("Replay qualification needs the lesson's origin source hash")
    lesson_id = _sha(record)
    rows = []
    task_ids = set()
    source_hashes = set()
    improvements = 0
    for paths in replay_pairs:
        if len(paths) != 3:
            raise ValueError("Each replay task requires baseline, neutral and guided receipts")
        pair = []
        for path, condition in zip(paths, ("baseline", "neutral", "guided"), strict=True):
            raw = path.read_bytes()
            receipt = json.loads(raw)
            required = {
                "schema",
                "task_id",
                "source_sha256",
                "split_sha256",
                "policy_sha256",
                "model_id",
                "condition",
                "accepted",
                "model_calls",
                "lesson_id",
            }
            if set(receipt) != required or receipt["schema"] != "atom-geos-lesson-replay-v1":
                raise ValueError("Replay receipt schema is invalid")
            if receipt["condition"] != condition or type(receipt["accepted"]) is not bool:
                raise ValueError("Replay condition or acceptance is invalid")
            if type(receipt["model_calls"]) is not int or receipt["model_calls"] < 0:
                raise ValueError("Replay call count is invalid")
            if not isinstance(receipt["task_id"], str) or not receipt["task_id"]:
                raise ValueError("Replay task ID is invalid")
            for key in ("source_sha256", "split_sha256", "policy_sha256"):
                value = receipt[key]
                if (
                    not isinstance(value, str)
                    or len(value) != 64
                    or any(char not in "0123456789abcdef" for char in value)
                ):
                    raise ValueError("Replay digest is invalid")
            if not isinstance(receipt["model_id"], str) or not receipt["model_id"]:
                raise ValueError("Replay model ID is invalid")
            if receipt["lesson_id"] != (lesson_id if condition == "guided" else None):
                raise ValueError("Replay lesson identity is invalid")
            pair.append((receipt, hashlib.sha256(raw).hexdigest()))
        baseline, neutral, guided = (item[0] for item in pair)
        for key in ("task_id", "source_sha256", "split_sha256", "policy_sha256", "model_id"):
            if baseline[key] != neutral[key] or baseline[key] != guided[key]:
                raise ValueError("Replay controls are not comparable")
        if baseline["task_id"] in task_ids or baseline["source_sha256"] in source_hashes:
            raise ValueError("Replay tasks and source hashes must be distinct")
        if baseline["source_sha256"] == origin_source_sha256:
            raise ValueError("Replay source must differ from the lesson origin")
        task_ids.add(baseline["task_id"])
        source_hashes.add(baseline["source_sha256"])
        if (baseline["accepted"] or neutral["accepted"]) and not guided["accepted"]:
            raise ValueError("Guidance regressed a previously accepted control task")
        improvements += int(guided["accepted"] and not baseline["accepted"] and not neutral["accepted"])
        rows.append(
            {
                "task_id": baseline["task_id"],
                "source_sha256": baseline["source_sha256"],
                "baseline_receipt_sha256": pair[0][1],
                "neutral_receipt_sha256": pair[1][1],
                "guided_receipt_sha256": pair[2][1],
                "baseline_accepted": baseline["accepted"],
                "neutral_accepted": neutral["accepted"],
                "guided_accepted": guided["accepted"],
                "baseline_calls": baseline["model_calls"],
                "neutral_calls": neutral["model_calls"],
                "guided_calls": guided["model_calls"],
            }
        )
    if improvement_metric == "acceptance" and improvements == 0:
        raise ValueError("No replay task improved acceptance over both controls")
    if improvement_metric == "model_calls":
        if any(not (row["baseline_accepted"] and row["neutral_accepted"] and row["guided_accepted"]) for row in rows):
            raise ValueError("Call-efficiency replay requires all conditions accepted on every task")
        if any(row["guided_calls"] > min(row["baseline_calls"], row["neutral_calls"]) for row in rows):
            raise ValueError("Guidance increased model calls on a replay task")
        if not any(row["guided_calls"] < min(row["baseline_calls"], row["neutral_calls"]) for row in rows):
            raise ValueError("No replay task reduced model calls below both controls")
    if sum(row["guided_calls"] - min(row["baseline_calls"], row["neutral_calls"]) for row in rows) > max_extra_calls:
        raise ValueError("Replay call increase exceeds the approved budget")
    qualified = {
        "schema": "atom-geos-qualified-lesson-v2",
        "approved": approved,
        "target_role": proposal.target_role,
        "replay": rows,
        "max_extra_calls": max_extra_calls,
        "improvement_metric": improvement_metric,
        "replay_reviewer": reviewer.strip(),
        "replay_notes": notes.strip(),
    }
    destination = approved_path.with_name(f"{_sha(qualified)}.qualified.json")
    destination.write_text(json.dumps(qualified, indent=2, allow_nan=False))
    return destination


def load_approved_guidance(paths: list[Path]) -> dict[str, str]:
    """Load only approved *and replay-qualified* guidance for a new version."""
    guidance = {}
    for path in paths:
        qualified = json.loads(path.read_text())
        if (
            path.name != f"{_sha(qualified)}.qualified.json"
            or qualified.get("schema") != "atom-geos-qualified-lesson-v2"
        ):
            raise ValueError("Qualified lesson hash mismatch")
        if len(qualified.get("replay", [])) < 2 or not qualified.get("replay_reviewer"):
            raise ValueError("Missing replay qualification")
        replay = qualified["replay"]
        if any((row["baseline_accepted"] or row["neutral_accepted"]) and not row["guided_accepted"] for row in replay):
            raise ValueError("Qualified lesson contains a replay regression")
        metric = qualified.get("improvement_metric", "acceptance")
        if metric == "acceptance":
            if not any(row["guided_accepted"] and not row["baseline_accepted"] and not row["neutral_accepted"] for row in replay):
                raise ValueError("Qualified lesson contains no replay improvement")
        elif metric == "model_calls":
            if (
                any(not (row["baseline_accepted"] and row["neutral_accepted"] and row["guided_accepted"]) for row in replay)
                or any(row["guided_calls"] > min(row["baseline_calls"], row["neutral_calls"]) for row in replay)
                or not any(row["guided_calls"] < min(row["baseline_calls"], row["neutral_calls"]) for row in replay)
            ):
                raise ValueError("Qualified lesson has no safe call-efficiency improvement")
        else:
            raise ValueError("Unknown qualified improvement metric")
        if (
            sum(row["guided_calls"] - min(row["baseline_calls"], row["neutral_calls"]) for row in replay)
            > qualified["max_extra_calls"]
        ):
            raise ValueError("Qualified lesson exceeds replay call budget")
        approved = qualified["approved"]
        record = approved["record"]
        if not approved["reviewer"] or not approved["notes"]:
            raise ValueError("Missing approval provenance")
        proposal = LearningProposal.model_validate(record["proposal"])
        if proposal.target_role in guidance:
            raise ValueError("Only one approved lesson per role may be loaded")
        guidance[proposal.target_role] = proposal.guidance
    return guidance


def bind_guidance_for_run(
    source_sha256: str,
    *,
    qualified_paths: tuple[Path, ...] = (),
    experimental_staged_path: Path | None = None,
) -> tuple[dict[str, str], dict]:
    """Bind one future run to reviewed guidance or an explicit study intervention.

    The returned role map is supplied to AgenticTranslationBackend.role_guidance.
    Metadata belongs in the run registration and physical-call ledger.  A staged
    intervention is for a controlled comparison only; it is never described as
    approved guidance.
    """
    if qualified_paths and experimental_staged_path is not None:
        raise ValueError("Qualified and experimental guidance cannot be mixed")
    if experimental_staged_path is not None:
        role, guidance, identifier = load_staged_guidance_for_study(experimental_staged_path)
        record = json.loads(experimental_staged_path.read_text())
        if source_sha256 == record["origin_source_sha256"]:
            raise ValueError("A transfer study cannot reuse the lesson origin source")
        return {role: guidance}, {
            "status": "experimental-unapproved",
            "lesson_ids": [identifier],
            "guidance_sha256": _sha({role: guidance}),
        }
    paths = tuple(qualified_paths)
    role_guidance = load_approved_guidance(list(paths))
    return role_guidance, {
        "status": "qualified" if paths else "none",
        "lesson_ids": [path.name.split(".")[0] for path in paths],
        "guidance_sha256": _sha(role_guidance),
    }


async def curate_and_stage(
    agent,
    artifact_root: Path,
    files: dict[str, str],
    directory: Path,
    *,
    origin_source_sha256: str | None = None,
    learning_objective: str = "Propose one narrow improvement for a future translation agent",
    lesson_kind: str = "rule",
):
    """Run the NOOA curator on verified finished artifacts, then stage its proposal."""
    packet = verified_packet(artifact_root, files)
    proposal = await agent.propose_lesson(
        {
            "objective": learning_objective,
            "evidence": packet,
            "allowed_roles": list(LearningProposal.model_fields["target_role"].annotation.__args__),
        }
    )
    proposal = normalize_verified_citations(proposal, packet)
    return stage_lesson(
        directory,
        proposal,
        packet,
        origin_source_sha256=origin_source_sha256,
        lesson_kind=lesson_kind,
    )


class APLEvidenceCuratorAgent:
    """APL-delegated, post-translation curator; never changes the current result."""

    capabilities = (
        "After a translation request has a terminal recorded result, inspect only "
        "operator-selected completed evidence and stage a cited lesson for a future run. "
        "Do not approve or activate the lesson or change translation acceptance."
    )

    def __init__(
        self,
        state,
        agent,
        lesson_dir: Path,
        evidence_files: dict[str, str],
        *,
        failure_evidence_files: dict[str, str] | None = None,
        origin_source_sha256: str | None = None,
    ):
        self.state = state
        self.agent = agent
        self.lesson_dir = lesson_dir
        self.evidence_files = dict(evidence_files)
        self.failure_evidence_files = dict(failure_evidence_files or {})
        self.origin_source_sha256 = origin_source_sha256
        if not self.evidence_files:
            raise ValueError("Curator requires an explicit evidence allowlist")

    async def run(self, task: str) -> str:
        result = self.state.translation_results.get(task)
        if not isinstance(result, dict):
            raise ValueError("Curator requires a completed translation result")
        receipt = result.get("receipt")
        if not isinstance(receipt, dict) or receipt.get("execution_status") not in {
            "completed",
            "failed",
            "cancelled",
        }:
            raise ValueError("Curator requires a terminal translation receipt")
        root = result.get("artifact_root")
        if not isinstance(root, str) or not root:
            raise ValueError("Curator requires a completed artifact root")
        files = self.evidence_files
        if receipt["execution_status"] == "failed" and self.failure_evidence_files:
            files = {
                key: relative
                for key, relative in self.failure_evidence_files.items()
                if (Path(root) / relative).is_file()
            }
            if not files:
                self.state.curation_results[task] = {"status": "skipped_no_completed_evidence"}
                return f"{task}: no completed failure evidence available for curation"
        staged = await curate_and_stage(
            self.agent,
            Path(root),
            files,
            self.lesson_dir,
            origin_source_sha256=self.origin_source_sha256,
        )
        self.state.curation_results[task] = {
            "status": "staged_unapproved",
            "lesson": str(staged),
            "evidence_ids": sorted(files),
        }
        return f"{task}: evidence lesson staged for review; not approved or activated"
