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


def stage_lesson(directory: Path, proposal: LearningProposal, packet: dict) -> Path:
    proposal = LearningProposal.model_validate(proposal)
    if not set(proposal.evidence_ids) <= set(packet):
        raise ValueError("The lesson cites evidence outside the verified packet")
    record = {
        "schema": "atom-geos-learning-v1",
        "proposal": proposal.model_dump(mode="json"),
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


def load_approved_guidance(paths: list[Path]) -> dict[str, str]:
    """Load only approved, hash-bound advisory text for a new backend version."""
    guidance = {}
    for path in paths:
        approved = json.loads(path.read_text())
        record = approved["record"]
        if path.name != f"{_sha(record)}.approved.json":
            raise ValueError("Approved lesson hash mismatch")
        if not approved["reviewer"] or not approved["notes"]:
            raise ValueError("Missing approval provenance")
        proposal = LearningProposal.model_validate(record["proposal"])
        if proposal.target_role in guidance:
            raise ValueError("Only one approved lesson per role may be loaded")
        guidance[proposal.target_role] = proposal.guidance
    return guidance


async def curate_and_stage(agent, artifact_root: Path, files: dict[str, str], directory: Path):
    """Run the NOOA curator on verified finished artifacts, then stage its proposal."""
    packet = verified_packet(artifact_root, files)
    proposal = await agent.propose_lesson(
        {
            "objective": "Propose one narrow improvement for a future translation agent",
            "evidence": packet,
            "allowed_roles": list(LearningProposal.model_fields["target_role"].annotation.__args__),
        }
    )
    return stage_lesson(directory, proposal, packet)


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
    ):
        self.state = state
        self.agent = agent
        self.lesson_dir = lesson_dir
        self.evidence_files = dict(evidence_files)
        self.failure_evidence_files = dict(failure_evidence_files or {})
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
        staged = await curate_and_stage(self.agent, Path(root), files, self.lesson_dir)
        self.state.curation_results[task] = {
            "status": "staged_unapproved",
            "lesson": str(staged),
            "evidence_ids": sorted(files),
        }
        return f"{task}: evidence lesson staged for review; not approved or activated"
