"""Isolated compiled-Fortran comparison for newly selected GEOS entry points."""

from __future__ import annotations

import hashlib
import json
from functools import partial
from pathlib import Path

from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import reference, validation


def frozen_splits(task: str):
    return list(validation.cases(task)), list(validation.cases(task, heldout=True))


class IsolatedNewTransferModel:
    source_name = "source.f90"

    def __init__(self, task: str, *, python: Path, python_base: Path,
                 site_packages: Path):
        if task not in reference.TASKS:
            raise ValueError("Unknown new-transfer task")
        self.task = task
        self.name = "geos-fv3-new-" + task + "-study"
        self.policy = "fv3-new-" + task + "-split-v1"
        development, heldout = frozen_splits(task)
        keys = ("precision", *validation.INPUTS[task], *validation.KEYWORDS[task])
        hashes = [
            {fingerprint({k: c[k] for k in keys}) for c in split}
            for split in (development, heldout)
        ]
        if (hashes[0] & hashes[1] or len(hashes[0]) != len(development)
                or len(hashes[1]) != len(heldout)):
            raise ValueError("Overlapping or duplicate new-routine inputs")
        self._development, self._heldout = canonical(development), canonical(heldout)
        self.runtime = {
            "python": Path(python).resolve(),
            "python_base": Path(python_base).resolve(),
            "site_packages": Path(site_packages).resolve(),
        }
        self.manifest = {
            "policy": self.policy, "task": task,
            "development_sha256": fingerprint(development),
            "heldout_sha256": fingerprint(heldout),
            "development_cases": len(development), "heldout_cases": len(heldout),
            "source_sha256": hashlib.sha256(reference.extract(task).encode()).hexdigest(),
            "upstream_file_sha256": hashlib.sha256(reference.verified_source(task).encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(reference.routine(task).encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != reference.extract(self.task):
            raise ValueError("Pinned new-routine source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(), specs,
            directory / "isolated-evaluation",
            timeout=3600 if seconds is None else min(seconds, 3600),
            cpu_seconds=1800,
            **self.runtime,
            build=partial(reference.build, task=self.task), run=reference.run,
            verified_source=partial(reference.extract, self.task),
            compare=validation.compare,
            input_names=validation.INPUTS[self.task],
            keyword_names=validation.KEYWORDS[self.task],
            kernel_name=self.task,
        )
        evidence = directory / "isolated-evaluation"
        for target, source in (
            ("cases.json", "cases.json"),
            ("reference.json", "oracle/reference.json"),
            ("observations.json", "candidate.stdout"),
        ):
            (directory / target).write_bytes((evidence / source).read_bytes())
        report["split"] = "heldout" if heldout else "development"
        report["split_sha256"] = self.manifest[
            "heldout_sha256" if heldout else "development_sha256"
        ]
        return report

    async def validate_development(self, directory, seconds, backend):
        return await self._evaluate(directory, seconds, backend, heldout=False)

    async def validate(self, directory, seconds, backend):
        return await self._evaluate(directory, seconds, backend, heldout=True)
