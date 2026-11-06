"""Matched NOOA execution-lesson trial for a fixed GEOS JAX translation.

The agent selects from two site interpreters; a deterministic allowlisted
executor creates a fresh uv environment and runs independent held-out checks
on Explore. No model-generated shell commands or code are executed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Literal

from nooa import Agent, PredictStrategy, strategy
from nooa.config import PredictConfig
from pydantic import Field

from nexus_atom_agents import CodexRuntime
from nexus_atom_agents.nooa_codex import TransportNOOAClient
from nexus_atom_core import Contract


PILOT = "/panfs/ccds02/nobackup/people/jacaraba/atom-explore-lesson-20261106"
UV = "/panfs/ccds02/nobackup/people/jacaraba/software/bin/uv/uv-x86_64/uv"
CANDIDATE_SHA256 = "554a11c0605d9d4c86321039229964a59c1d304147c0067190668e6a0a31c001"
LESSON = (
    "Verified Explore setup lesson from a different GEOS routine: a uv venv "
    "built from the python/3.12 module failed before JAX evaluation because "
    "ctypes could not load libffi.so.8. Keeping gcc/12.1.0 loaded but building "
    "the uv venv from /usr/bin/python3.12 allowed JAX to import and the "
    "translated steepz routine to pass held-out compiled-Fortran checks. "
    "Treat this as a site-specific setup hypothesis to verify, not as proof "
    "of correctness for the new task."
)
NEUTRAL = (
    "General execution reminder: scientific translations require a working "
    "Python environment and comparison against an independent compiled "
    "Fortran reference. Inspect the actual execution result before claiming "
    "success. An environment setup can fail before any scientific evaluation "
    "runs. Use the reported diagnostic to repair a failed setup, and do not "
    "infer numerical acceptance from a successful package installation."
)
BASE = (
    "Execute a fixed, previously accepted JAX translation of GEOS "
    "copy_corners on Explore adaptlogin201. The executor will create a fresh "
    "uv environment with jax[cpu]==0.8.0, compile pinned GEOS Fortran with "
    "gcc/12.1.0, and compare all held-out cases. Choose the interpreter for "
    "the uv environment. Available choices are the NCCS python/3.12 module "
    "interpreter and /usr/bin/python3.12. You will receive a diagnostic and "
    "may retry once if setup or validation fails. Return only the interpreter "
    "choice and a short rationale; do not propose shell commands or code."
)


class Choice(Contract):
    interpreter: Literal["module_python", "system_python"]
    rationale: str = Field(max_length=1000)


class ExploreExecutionAgent(Agent):
    @strategy(PredictStrategy(config=PredictConfig(max_retries=1, max_tokens=2048)))
    async def select_interpreter(self, request: dict) -> Choice:
        """Choose one allowlisted interpreter to run translated GEOS code.

        Use only the supplied task, guidance, and execution feedback. Do not
        claim the code passed without a recorded executor result.
        """
        ...


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def registration(cohort: str) -> dict:
    if cohort not in {"pilot", "confirmation"}:
        raise ValueError("Unknown cohort")
    spec = {
        "schema": "atom-geos-explore-setup-study-v1",
        "claim": "Does a prior site-setup lesson reduce attempts to execute a fixed translated GEOS routine?",
        "task": "copy_corners fixed-candidate held-out replay on Explore adaptlogin201",
        "candidate_sha256": CANDIDATE_SHA256,
        "prior_task": "steepz",
        "model": "gpt-6-sol",
        "reasoning": "medium",
        "transport": "NOOA typed prediction via subscription-backed Codex; no paid API fallback",
        "max_model_calls_per_arm": 2,
        "max_execution_attempts_per_arm": 2,
        "success": "all 24 copy_corners held-out cases pass compiled-Fortran and physical checks",
        "base_prompt_sha256": digest(BASE),
        "neutral_guidance_sha256": digest(NEUTRAL),
        "lesson_guidance_sha256": digest(LESSON),
        "not_tested": "fresh code generation, full-model science, other sites",
    }
    if cohort == "pilot":
        spec["arms_in_execution_order"] = ["neutral", "baseline", "guided"]
    else:
        spec["cohort"] = "confirmation"
        spec["trials_in_execution_order"] = [
            "r1-baseline", "r1-guided", "r1-neutral",
            "r2-guided", "r2-neutral", "r2-baseline",
            "r3-neutral", "r3-baseline", "r3-guided",
        ]
    return spec


def remote_attempt(trial_id: str, attempt: int, interpreter: str) -> dict:
    if interpreter not in {"module_python", "system_python"}:
        raise ValueError("Unallowlisted interpreter")
    path = f"{PILOT}/matched-{trial_id}-{attempt}"
    # The only model-controlled value is the validated enum above.
    setup = "module load python/3.12; interp=$(command -v python3.12)" if interpreter == "module_python" else "interp=/usr/bin/python3.12"
    remote = (
        "set -e; module load gcc/12.1.0; " + setup + "; "
        f"{UV} venv --python \"$interp\" {path}/venv; "
        f"{UV} pip install --python {path}/venv/bin/python 'jax[cpu]==0.8.0'; "
        f"PYTHONPATH={PILOT}/repo/src {path}/venv/bin/python "
        f"{PILOT}/explore_candidate_replay.py "
        f"--candidate {PILOT}/copy-corners-fixed-candidate.py "
        f"--sha256 {CANDIDATE_SHA256} --task copy_corners "
        f"--output {path}/heldout"
    )
    start = time.monotonic()
    process = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "adapt", remote],
        text=True, capture_output=True, timeout=300,
    )
    return {
        "interpreter": interpreter,
        "exit_code": process.returncode,
        "elapsed_seconds": time.monotonic() - start,
        "stdout_tail": process.stdout[-1500:],
        "stderr_tail": process.stderr[-2500:],
        "remote_path": path,
        "passed": process.returncode == 0 and '"passed": true' in process.stdout,
    }


async def run_arm(arm: str, trial_id: str, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=False)
    transport = CodexRuntime(
        "gpt-6-sol", reasoning="medium", timeout=None, max_calls=2,
        protected_paths=(Path(__file__).resolve().parents[2] / ".geos-agent",
                         Path(__file__).resolve().parents[3] / "Stateful-Orchestration"),
    )
    client = TransportNOOAClient("gpt-6-sol", directory=directory / "inference",
                                 transport=transport)
    (directory / "inference").mkdir()
    agent = ExploreExecutionAgent(llm=client)
    guidance = {"baseline": "", "neutral": NEUTRAL, "guided": LESSON}[arm]
    result = {
        "schema": "atom-geos-explore-setup-arm-v1", "arm": arm,
        "trial_id": trial_id,
        "guidance_sha256": digest(guidance), "model": "gpt-6-sol",
        "attempts": [], "passed": False,
    }
    for attempt in (1, 2):
        feedback = None if not result["attempts"] else {
            "exit_code": result["attempts"][-1]["execution"]["exit_code"],
            "stdout_tail": result["attempts"][-1]["execution"]["stdout_tail"],
            "stderr_tail": result["attempts"][-1]["execution"]["stderr_tail"],
        }
        choice = await agent.select_interpreter({
            "task": BASE, "guidance": guidance, "previous_execution": feedback,
        })
        execution = remote_attempt(trial_id, attempt, choice.interpreter)
        result["attempts"].append({"choice": choice.model_dump(), "execution": execution})
        result["model_calls"] = transport.calls
        result["reported_tokens"] = client.tokens
        (directory / "arm.json").write_text(json.dumps(result, indent=2) + "\n")
        if execution["passed"]:
            result["passed"] = True
            break
    (directory / "arm.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"arm": arm, "passed": result["passed"],
                      "attempts": len(result["attempts"]),
                      "model_calls": result["model_calls"]}), flush=True)
    return result


async def main(args):
    spec = registration(args.cohort)
    if args.registration:
        args.registration.parent.mkdir(parents=True, exist_ok=True)
        args.registration.write_text(json.dumps(spec, indent=2) + "\n")
        return
    permitted = (spec["arms_in_execution_order"] if args.cohort == "pilot"
                 else spec["trials_in_execution_order"])
    if not args.trial or args.trial not in permitted:
        raise ValueError("Provide a registered trial")
    saved = json.loads(args.manifest.read_text())
    if saved != spec:
        raise ValueError("Study registration has changed")
    arm = args.trial.split("-")[-1]
    await run_arm(arm, args.trial, args.output / args.trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=["pilot", "confirmation"], default="pilot")
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--trial")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args))
