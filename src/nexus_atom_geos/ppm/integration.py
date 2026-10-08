"""FV3 adapter for the existing bounded translation component; no provider calls."""

import json
import sys
from pathlib import Path

from nexus_atom_core import ResourceRequest
from nexus_atom_hpc import Environment, JobSpec, LocalScheduler

from .reference import extract
from .validation import cases, compare


class PPMJaxBackend:
    name = "jax-fv3-ppm-v1"
    version = "1"
    output_name = "candidate.py"
    environment = {"JAX_PLATFORMS": "cpu", "JAX_ENABLE_X64": "1"}

    def translate(self, source):
        extract(source)  # Reject source drift; this is a reviewed pinned-source port.
        return Path(__file__).with_name("kernel.py").read_text()

    def validation_command(self, directory):
        return (sys.executable, "-m", "nexus_atom_geos.ppm.validation", "candidate", str(directory))


class FV3PPMModel:
    name = "geos-fv3-ppm"
    policy = "fv3-ppm-full-tile-v1"
    version = "1"
    source_name = "source.f90"

    async def validate(self, directory, seconds, backend):
        specs = list(cases())
        (directory / "cases.json").write_text(json.dumps(specs, allow_nan=False))
        scheduler = LocalScheduler()
        reference_bytes = None
        for step, argv in (
            (
                "reference",
                (
                    sys.executable,
                    "-m",
                    "nexus_atom_geos.ppm.validation",
                    "reference",
                    str(directory),
                ),
            ),
            ("candidate", backend.validation_command(directory)),
        ):
            _, status = await scheduler.run(
                JobSpec(
                    argv=argv,
                    cwd=directory,
                    output_directory=directory / "jobs" / step,
                    resources=ResourceRequest(walltime="00:10:00"),
                    environment=Environment(variables=backend.environment),
                )
            )
            if status.state != "succeeded":
                raise ValueError(f"{step} failed; inspect job logs")
            if step == "reference":
                reference_bytes = (directory / "reference.json").read_bytes()
        if (directory / "reference.json").read_bytes() != reference_bytes:
            raise ValueError("Reference evidence changed during candidate execution")
        reference = json.loads(reference_bytes)
        rows = json.loads((directory / "observations.json").read_text())["cases"]
        return compare(rows, reference, specs)
