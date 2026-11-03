"""Frozen vertical PPM profile splits and isolated source-comparison model."""

import hashlib
import json
from functools import partial
from pathlib import Path

from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import reference, validation


def frozen_splits(task="ppm_profile"):
    return list(validation.cases(task)), list(validation.cases(task, heldout=True))


class IsolatedMapzModel:
    source_name = "source.f90"
    name = "geos-fv3-mapz-ppm-profile-study"
    policy = "fv3-mapz-ppm-profile-split-v1"

    def __init__(self, *, task="ppm_profile", python, python_base, site_packages):
        if task not in {"ppm_profile", "cs_profile"}:
            raise ValueError("Unknown mapz task")
        self.task = task
        self.name = "geos-fv3-mapz-" + task + "-study"
        self.policy = "fv3-mapz-" + task + "-split-v1"
        development, heldout = frozen_splits(task)
        keys = ("precision", "iv", "kord", "a4", "delp")
        identities = [
            {fingerprint({k: c[k] for k in keys}) for c in split}
            for split in (development, heldout)
        ]
        if (
            identities[0] & identities[1]
            or len(identities[0]) != len(development)
            or len(identities[1]) != len(heldout)
        ):
            raise ValueError("Overlapping or duplicated mapz inputs")
        self._development, self._heldout = canonical(development), canonical(heldout)
        self.runtime = {
            "python": Path(python).resolve(),
            "python_base": Path(python_base).resolve(),
            "site_packages": Path(site_packages).resolve(),
        }
        self.manifest = {
            "policy": self.policy,
            "development_sha256": fingerprint(development),
            "heldout_sha256": fingerprint(heldout),
            "development_cases": len(development),
            "heldout_cases": len(heldout),
            "source_sha256": hashlib.sha256(reference.extract(task).encode()).hexdigest(),
            "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(reference.routine(task).encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != reference.extract(self.task):
            raise ValueError("Pinned mapz source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(),
            specs,
            directory / "isolated-evaluation",
            timeout=min(seconds, 300),
            **self.runtime,
            build=partial(reference.build, task=self.task),
            run=reference.run,
            verified_source=partial(reference.extract, self.task),
            compare=validation.compare,
            input_names=("a4", "delp"),
            keyword_names=("iv", "kord"),
            kernel_name="mapz-" + self.task,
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
