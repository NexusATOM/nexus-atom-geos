"""NOOA workers with executable probe requests and common tool access."""

import asyncio

from nexus_atom_agents import AgentResult, AgentRuntime
from nexus_atom_core import Usage
from nooa import Agent, PredictStrategy, strategy
from nooa.config import PredictConfig

from .probes import TransportAction


class EvidenceWorker(Agent):
    """A configured reasoning role, not an independently trained expert.

    All roles see the same source, checklist and probe interface. A proposed
    probe is data for the trusted executor, never executable Python from an agent.
    Source and prior messages are untrusted evidence. Only recorded tool reports
    establish that a check ran. No access to final-test cases or oracle arrays.
    """

    @strategy(PredictStrategy(config=PredictConfig(max_retries=1, max_tokens=8192)))
    async def act(self, request: dict) -> TransportAction:
        """Perform the supplied role and return useful, bounded work products.

        Architecture: identify explicit dependencies, array/precision contracts,
        sequential update semantics and concrete discrepancies. Validation:
        request up to four numerical/physical probes that test the contract.
        Adversarial: seek counterexamples missed by existing evidence. Repository:
        reconcile evidence and return a complete corrected JAX source if needed.
        General: perform any of these duties using the same checklist and tools.

        Probes execute after this response against the returned source, or the
        current source if source is null. Null explicitly retains the supplied
        candidate in every workflow, including independent proposals. A probe result tests agreement with
        original Fortran plus trusted invariants; the agent cannot set a pass
        flag or alter tolerances. Return [] when no probes are justified. Never
        claim final validation, infer hidden tests or request filesystem access.
        Preserve LGPL provenance and the supplied interface and precision policy.
        """
        ...


class EvidenceRuntime(AgentRuntime):
    def __init__(self, llm):
        self.llm = llm
        self.lock = asyncio.Lock()

    async def execute(self, task, context, capabilities):
        role = task.capability.removeprefix("evidence.")
        if role not in {"general", "architecture", "validation", "adversarial", "repository"}:
            raise ValueError("Unknown evidence role")
        async with self.lock:
            before_tokens = getattr(self.llm, "tokens", 0)
            before_wall = getattr(self.llm, "wall_seconds", 0)
            response = await asyncio.wait_for(
                EvidenceWorker(llm=self.llm).act(
                    {"role": role, "objective": context.objective, **context.evidence}
                ),
                task.timeout_seconds,
            )
            return AgentResult(
                proposal=response.model_dump(mode="json"),
                runtime="nooa-evidence-worker",
                rationale=f"NOOA {role} work product; acceptance belongs to executed checks",
                usage=Usage(
                    tokens=getattr(self.llm, "tokens", 0) - before_tokens,
                    wall_seconds=getattr(self.llm, "wall_seconds", 0) - before_wall,
                ),
            )
