"""Model-independent NOOA role adapter for the bounded translation backend.

The caller supplies a UnifiedLLM client. Model selection, authentication and
physical-call budgeting belong below this adapter; evaluator authority is above it.
"""

from __future__ import annotations

import asyncio
import hashlib
import time

from nexus_atom_agents import AgentResult, AgentRuntime
from nexus_atom_core import Usage

from .handoffs import HandoffLog, digest, utc_now


class GEOSTranslationRuntime(AgentRuntime):
    def __init__(self, llm, *, generalist_optimization: bool = False, handoff_sink=None):
        self.llm = llm
        self.generalist_optimization = generalist_optimization
        self.handoff_sink = handoff_sink
        # Serialize access to client counters and isolate role conversation histories.
        self._lock = asyncio.Lock()

    async def execute(self, task, context, capabilities):
        from geos_agents.agents import (
            AccelerationAgent,
            AdversarialAgent,
            PerformanceAgent,
            RepositoryAgent,
            ValidationAgent,
        )

        roles = {
            "translation.generate": (RepositoryAgent, "translate"),
            "translation.revise": (RepositoryAgent, "translate"),
            "translation.self_review": (RepositoryAgent, "review_translation"),
            "translation.self_review_second": (RepositoryAgent, "review_translation"),
            "translation.specialist": (ValidationAgent, "review_translation"),
            "translation.adversarial": (AdversarialAgent, "review_translation"),
            "translation.acceleration": (AccelerationAgent, "optimize_translation"),
            "translation.performance": (PerformanceAgent, "review_translation_performance"),
        }
        if self.generalist_optimization:
            roles["translation.acceleration"] = (RepositoryAgent, "optimize_translation")
            roles["translation.performance"] = (RepositoryAgent, "review_performance")
        if task.capability not in roles:
            raise ValueError("Unsupported GEOS translation capability")
        agent_class, method = roles[task.capability]
        async with self._lock:
            before_tokens = getattr(self.llm, "tokens", None)
            before_wall = getattr(self.llm, "wall_seconds", None)
            agent = agent_class(llm=self.llm)
            request = {"objective": context.objective, **context.evidence}
            role_guidance = request.get("curated_role_guidance")
            if role_guidance is not None and (
                not isinstance(role_guidance, str) or not role_guidance.strip()
            ):
                raise ValueError("Role guidance must be bounded nonempty text")
            started_at = utc_now()
            started = time.monotonic()
            outcome = None
            error_type = None
            try:
                result = await asyncio.wait_for(
                    getattr(agent, method)(request), task.timeout_seconds
                )
                outcome = result.model_dump(mode="json")
                return_value = AgentResult(
                    proposal=outcome,
                    rationale=f"NOOA {agent_class.__name__}.{method}; advisory output, not executed validation",
                    runtime="nooa",
                    usage=Usage(
                        tokens=self.llm.tokens - before_tokens if before_tokens is not None else 0,
                        wall_seconds=self.llm.wall_seconds - before_wall
                        if before_wall is not None
                        else 0,
                    ),
                )
            except BaseException as exc:
                error_type = type(exc).__name__
                raise
            finally:
                event = {
                    "task_id": task.id,
                    "capability": task.capability,
                    "agent": agent_class.__name__,
                    "method": method,
                    "started_at_utc": started_at,
                    "completed_at_utc": utc_now(),
                    "elapsed_seconds": time.monotonic() - started,
                    "status": "completed" if error_type is None else "failed",
                    "input_sha256": digest(request),
                    "role_guidance_sha256": hashlib.sha256(role_guidance.encode()).hexdigest()
                    if role_guidance is not None
                    else None,
                    "output_sha256": digest(outcome) if outcome is not None else None,
                    "error_type": error_type,
                    "reported_tokens": self.llm.tokens - before_tokens
                    if before_tokens is not None
                    else None,
                }
                record = HandoffLog(context.directory / "handoffs.jsonl").append(event)
                if self.handoff_sink is not None:
                    self.handoff_sink(record)
            return return_value
