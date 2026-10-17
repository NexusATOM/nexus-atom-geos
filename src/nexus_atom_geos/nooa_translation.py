"""Model-independent NOOA role adapter for the bounded translation backend.

The caller supplies a UnifiedLLM client. Model selection, authentication and
physical-call budgeting belong below this adapter; evaluator authority is above it.
"""

from __future__ import annotations

import asyncio

from nexus_atom_agents import AgentResult, AgentRuntime
from nexus_atom_core import Usage


class GEOSTranslationRuntime(AgentRuntime):
    def __init__(self, llm, *, generalist_optimization: bool = False):
        self.llm = llm
        self.generalist_optimization = generalist_optimization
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
            result = await asyncio.wait_for(
                getattr(agent, method)({"objective": context.objective, **context.evidence}),
                task.timeout_seconds,
            )
            usage = Usage(
                tokens=self.llm.tokens - before_tokens if before_tokens is not None else 0,
                wall_seconds=self.llm.wall_seconds - before_wall if before_wall is not None else 0,
            )
            return AgentResult(
                proposal=result.model_dump(mode="json"),
                rationale=f"NOOA {agent_class.__name__}.{method}; advisory output, not executed validation",
                runtime="nooa",
                usage=usage,
            )
