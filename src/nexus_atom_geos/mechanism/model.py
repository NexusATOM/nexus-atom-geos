"""Trusted probe execution and an independent final acceptance gate."""

import asyncio
import hashlib
import json
import re
import time
from functools import partial
from pathlib import Path

from nexus_atom_hpc.sandbox import SandboxExecutionError

from ..complexity import reference, validation
from ..complexity.study import IsolatedComplexityModel
from ..kernel_evaluation import evaluate
from .probes import TransportProbe


def runtime_failure(exc):
    """Only a traceback inside the submitted candidate is repair feedback.

    Setup, reference, inspection and sandbox-infrastructure failures stay fatal.
    Raw stderr is retained privately by the executor; prompts receive no paths.
    """
    text = exc.stderr.decode(errors="replace")
    if not re.search(r'File "[^"\n]*/candidate\.py", line \d+', text):
        raise exc
    lines = [
        line for line in text.splitlines() if re.match(r"^[A-Za-z]+(?:Error|Exception):", line)
    ]
    diagnostic = (
        lines[-1] if lines else "Candidate execution failed; inspect retained diagnostic record."
    )
    diagnostic = re.sub(r"/(?:Users|private|var|tmp)/[^\s\"']+", "[local-path]", diagnostic)
    return dict(passed=False, failure_kind="candidate_runtime", diagnostic=diagnostic[:500])


class MechanismModel(IsolatedComplexityModel):
    def __init__(self, *, inspection_dir, **runtime):
        super().__init__("fv_tp_2d", **runtime)
        self.name = "geos-fv3-transport-mechanism"
        self.policy = "shared-proposal-mechanism-v1"
        self.inspection_dir = Path(inspection_dir)
        self.inspection_dir.mkdir(parents=True, exist_ok=True)
        self.smoke = [
            c
            for c in validation.cases("fv_tp_2d")
            if c["field"].endswith("constant")
            and c["order"] in (5, 8)
            and c["cx"] > 0
            and not c["mass_mode"]
        ]
        assert len(self.smoke) == 4
        self.version = (
            "mechanism-v2-"
            + hashlib.sha256(json.dumps(self.smoke, sort_keys=True).encode()).hexdigest()
        )

    def probe_schema(self):
        return dict(
            request=TransportProbe.model_json_schema(),
            maximum_per_action=4,
            domain="Periodic uniform Cartesian no-damping transport; 6x8 physical cells; both precisions. Final inputs are never returned.",
            semantics="The parent executes original Fortran and the current candidate and returns numerical/physical pass/fail. These reports cannot change final-test policy.",
        )

    async def inspect(self, directory, seconds, backend):
        candidate = directory / backend.output_name
        sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
        record = self.inspection_dir / (sha + ".review.json")
        pending = self.inspection_dir / (sha + ".pending.json")
        pending.write_text(json.dumps(dict(candidate=str(candidate), sha256=sha)))
        deadline = time.monotonic() + min(seconds, 180)
        while not record.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Candidate inspection was not recorded within 180 seconds")
            await asyncio.sleep(0.5)
        approval = json.loads(record.read_text())
        if (
            approval.get("sha256") != sha
            or approval.get("decision") != "execute"
            or not approval.get("notes")
            or not approval.get("reviewer")
        ):
            raise ValueError("Explicit source inspection required")
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != sha:
            raise ValueError("Candidate changed after inspection")
        (directory / "inspection.json").write_text(json.dumps(approval, indent=2))

    async def checked(self, directory, seconds, backend, specs, name):
        if (directory / self.source_name).read_text() != reference.verified_source("fv_tp_2d"):
            raise ValueError("Reference source mismatch")
        await self.inspect(directory, seconds, backend)
        try:
            report = await evaluate(
                (directory / backend.output_name).read_text(),
                specs,
                directory / name,
                timeout=min(seconds, 120),
                **self.runtime,
                build=partial(reference.build, task="fv_tp_2d"),
                run=reference.run,
                verified_source=partial(reference.verified_source, "fv_tp_2d"),
                compare=validation.compare,
                input_names=("q",),
                keyword_names=validation.KEYWORDS["fv_tp_2d"],
                kernel_name="mechanism-probe",
            )
        except SandboxExecutionError as exc:
            report = runtime_failure(exc)
        (directory / (name + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False))
        return report

    async def validate_development(self, directory, seconds, backend):
        return await self.checked(directory, seconds, backend, self.smoke, "smoke")

    async def probe_development(self, directory, seconds, backend, probes):
        cases, requests = {}, {}
        for raw in probes:
            probe = TransportProbe.model_validate(raw)
            case = probe.case()
            cases[case["id"]] = case
            requests[case["id"]] = probe.model_dump(mode="json")
        if not cases or len(cases) > 32:
            raise ValueError("One to 32 distinct accumulated probes required")
        report = await self.checked(directory, seconds, backend, list(cases.values()), "probes")
        # Return the exact data request beside its ID, never reference arrays.
        report["probe_requests"] = requests
        (directory / "probes.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        return report

    async def validate(self, directory, seconds, backend):
        # Preserve the full independent final split; no agent can call this tool.
        await self.inspect(directory, seconds, backend)
        return await super().validate(directory, seconds, backend)
