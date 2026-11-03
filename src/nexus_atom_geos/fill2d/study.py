"""Isolated JAX evaluation for the bounded pinned fill2D experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import reference, validation


def frozen_splits():
    return list(validation.cases()), list(validation.cases(heldout=True))


class IsolatedFill2DModel:
    name = "geos-fv3-fill2d-study"
    policy = "fv3-fill2d-periodic-tile-v1"
    source_name = "source.f90"

    def __init__(self, *, python: Path, python_base: Path, site_packages: Path):
        dev, held = frozen_splits()
        keys = ("precision", "q", "delp", "area")
        ids = [{fingerprint({k: c[k] for k in keys}) for c in split} for split in (dev, held)]
        if ids[0] & ids[1] or len(ids[0]) != len(dev) or len(ids[1]) != len(held):
            raise ValueError("Overlapping or duplicate fill2D numerical inputs")
        self._development, self._heldout = canonical(dev), canonical(held)
        self.runtime = {
            "python": Path(python).resolve(),
            "python_base": Path(python_base).resolve(),
            "site_packages": Path(site_packages).resolve(),
        }
        self.manifest = {
            "policy": self.policy,
            "development_sha256": fingerprint(dev),
            "heldout_sha256": fingerprint(held),
            "development_cases": len(dev),
            "heldout_cases": len(held),
            "source_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(reference.routine().encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != reference.verified_source():
            raise ValueError("Pinned fill2D source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(),
            specs,
            directory / "isolated-evaluation",
            timeout=min(seconds, 300),
            **self.runtime,
            build=reference.build,
            run=reference.run,
            verified_source=reference.verified_source,
            compare=validation.compare,
            input_names=("q", "delp", "area"),
            keyword_names=(),
            kernel_name="fill2d",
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
