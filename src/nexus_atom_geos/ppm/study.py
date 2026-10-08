"""Frozen PPM case splits and an isolated evaluator for agentic translation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .isolated import evaluate
from .reference import verified_source
from .validation import _cases


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def input_fingerprint(case):
    return fingerprint(
        {
            k: case[k]
            for k in (
                "precision",
                "axis",
                "order",
                "nested",
                "grid_type",
                "lim_fac",
                "q",
                "c",
                "spacing",
            )
        }
    )


def frozen_splits(*, pilot=True):
    development = list(_cases(8, 3, quick=pilot, seed=1907))
    heldout = list(_cases(11, 4, quick=pilot, seed=271828))
    if pilot:
        development = [
            c for c in development if c["nested"] and c["field"] in ("positive", "signed")
        ]
        heldout = [c for c in heldout if c["nested"] and c["field"] in ("smooth", "step")]
    return development, heldout


class IsolatedPPMStudyModel:
    name, policy, source_name = "geos-fv3-ppm-study", "fv3-ppm-split-v1", "source.f90"

    def __init__(
        self, development, heldout, *, python: Path, python_base: Path, site_packages: Path
    ):
        if not development or not heldout:
            raise ValueError("Both development and held-out cases are required")
        all_cases = [*development, *heldout]
        if len({c["id"] for c in all_cases}) != len(all_cases):
            raise ValueError("Case IDs must be unique across the split")
        dev_hashes = {input_fingerprint(c) for c in development}
        held_hashes = {input_fingerprint(c) for c in heldout}
        if dev_hashes & held_hashes:
            raise ValueError("Development and held-out inputs overlap")
        if len(dev_hashes) != len(development) or len(held_hashes) != len(heldout):
            raise ValueError("Duplicate numerical inputs within a split")
        # Store canonical bytes rather than retaining caller-owned mutable lists.
        self._development, self._heldout = canonical(development), canonical(heldout)
        self.runtime = dict(
            python=Path(python).resolve(),
            python_base=Path(python_base).resolve(),
            site_packages=Path(site_packages).resolve(),
        )
        self.manifest = dict(
            policy=self.policy,
            development_sha256=fingerprint(development),
            heldout_sha256=fingerprint(heldout),
            development_cases=len(development),
            heldout_cases=len(heldout),
            source_sha256=hashlib.sha256(verified_source().encode()).hexdigest(),
        )
        self.version = "split-v1-" + fingerprint(
            {**self.manifest, "runtime": {k: str(v) for k, v in self.runtime.items()}}
        )

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        specs = json.loads(self._heldout if heldout else self._development)
        if (directory / self.source_name).read_text() != verified_source():
            raise ValueError("PPM study source differs from the pinned original")
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(),
            specs,
            directory / "isolated-evaluation",
            timeout=min(seconds, 300),
            **self.runtime,
        )
        # Root evidence names preserve the existing translation evaluator contract.
        evidence = directory / "isolated-evaluation"
        for target, source in (
            ("cases.json", "cases.json"),
            ("reference.json", "oracle/reference.json"),
        ):
            (directory / target).write_bytes((evidence / source).read_bytes())
        (directory / "observations.json").write_bytes((evidence / "candidate.stdout").read_bytes())
        report["split"] = "heldout" if heldout else "development"
        report["split_sha256"] = self.manifest[
            "heldout_sha256" if heldout else "development_sha256"
        ]
        return report

    async def validate_development(self, directory, seconds, backend):
        return await self._evaluate(directory, seconds, backend, heldout=False)

    async def validate(self, directory, seconds, backend):
        return await self._evaluate(directory, seconds, backend, heldout=True)
