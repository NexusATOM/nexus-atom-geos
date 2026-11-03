"""Prospective scalar-profile inputs and isolated compiled-source evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import reference, scalar_reference, validation


def cases(*, heldout: bool = False):
    rng = np.random.default_rng(418619 if heldout else 733891)
    split = "heldout" if heldout else "development"
    im, km = (4, 13) if heldout else (3, 11)
    levels = np.arange(km)[None, :]
    columns = np.arange(im)[:, None]
    thickness = rng.uniform(0.35, 2.5, (im, km))
    for precision in validation.TOLERANCES:
        for iv in (0, 1, -1):
            for kord in (9, 10, 15):
                for field in ("constant", "smooth", "step"):
                    if field == "constant":
                        center = np.full((im, km), 1.25)
                    elif field == "smooth":
                        center = 0.6 + 0.35 * np.sin(0.8 * levels + 0.4 * columns)
                    else:
                        center = np.where(levels < km // 2, 0.12, 1.8)
                        center = np.broadcast_to(center, (im, km)).copy()
                    if iv == -1 and field != "constant":
                        center = center - 0.9
                    a4 = np.zeros((4, im, km))
                    a4[0] = center
                    yield {
                        "id": f"scalar-{split}-{precision}-{iv}-{kord}-{field}",
                        "precision": precision, "iv": iv, "kord": kord,
                        "field": field, "qmin": 0.2,
                        "a4": np.asarray(a4, dtype=precision).tolist(),
                        "delp": np.asarray(thickness, dtype=precision).tolist(),
                    }


def frozen_splits():
    return list(cases()), list(cases(heldout=True))


def compare(rows, references, specs):
    report = validation.compare(rows, references, specs)
    report["policy"] = "fv3-mapz-scalar-profile-v1"
    report["limitations"] = [
        "Routine-level vertical reconstruction only; no full GEOS integration",
        "Pinned no-BOT_MONO branch, iv -1/0/1, kord 9/10/15, qmin=0.2",
    ]
    return report


class IsolatedScalarModel:
    source_name = "source.f90"
    name = "geos-fv3-mapz-scalar-profile-study"
    policy = "fv3-mapz-scalar-profile-split-v1"

    def __init__(self, *, python, python_base, site_packages):
        development, heldout = frozen_splits()
        keys = ("precision", "iv", "kord", "qmin", "a4", "delp")
        identities = [{fingerprint({k: c[k] for k in keys}) for c in split}
                      for split in (development, heldout)]
        if (identities[0] & identities[1]
                or len(identities[0]) != len(development)
                or len(identities[1]) != len(heldout)):
            raise ValueError("Overlapping or duplicated scalar-profile inputs")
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
            "source_sha256": hashlib.sha256(scalar_reference.extract().encode()).hexdigest(),
            "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(scalar_reference.routine().encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != scalar_reference.extract():
            raise ValueError("Pinned scalar_profile source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(), specs,
            directory / "isolated-evaluation",
            timeout=300 if seconds is None else min(seconds, 300),
            **self.runtime, build=scalar_reference.build, run=scalar_reference.run,
            verified_source=scalar_reference.extract, compare=compare,
            input_names=("a4", "delp"), keyword_names=("iv", "kord", "qmin"),
            kernel_name="mapz-scalar_profile",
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
