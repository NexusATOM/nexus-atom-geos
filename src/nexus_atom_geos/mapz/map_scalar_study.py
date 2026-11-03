"""Prospective GEOS map_scalar cases and independent acceptance checks."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import map_scalar_reference, reference

TOLERANCES = {"float64": (8e-11, 8e-11), "float32": (9e-5, 9e-5)}


def cases(*, heldout=False):
    rng = np.random.default_rng(891443 if heldout else 728132)
    split = "heldout" if heldout else "development"
    im, km = (4, 13) if heldout else (3, 11)
    for precision in TOLERANCES:
        for iv in (0, 1):
            for kord in (6, 9):
                for field in ("constant", "smooth", "step"):
                    for grid in ("aligned", "remapped"):
                        old = rng.uniform(0.6, 1.6, (im, km))
                        old = old / old.sum(axis=1, keepdims=True)
                        pe1 = np.concatenate((
                            np.full((im, 1), 100.),
                            100. + 900. * np.cumsum(old, axis=1),
                        ), axis=1)
                        if grid == "aligned":
                            pe2 = pe1.copy()
                            gmao_bot = gmao_top = False
                        else:
                            kn = km - 2
                            new = rng.uniform(0.6, 1.6, (im, kn))
                            new = new / new.sum(axis=1, keepdims=True)
                            pe2 = np.concatenate((
                                np.full((im, 1), 80.),
                                80. + 970. * np.cumsum(new, axis=1),
                            ), axis=1)
                            gmao_bot = gmao_top = True
                        # Avoid float32 roundoff at the end pressure edges.
                        pe1[:, -1] = 1000.
                        pe2[:, -1] = 1000. if grid == "aligned" else 1050.
                        levels = np.arange(km)[None, :]
                        columns = np.arange(im)[:, None]
                        if field == "constant":
                            q1 = np.full((im, km), 1.25)
                        elif field == "smooth":
                            q1 = 1.0 + 0.3 * np.sin(0.7 * levels + 0.3 * columns)
                        else:
                            q1 = np.broadcast_to(
                                np.where(levels < km // 2, 0.15, 1.8), (im, km)
                            ).copy()
                        yield {
                            "id": f"map-scalar-{split}-{precision}-{iv}-{kord}-{field}-{grid}",
                            "precision": precision, "iv": iv, "kord": kord,
                            "qmin": 0., "field": field, "grid": grid,
                            "gmao_bot": gmao_bot, "gmao_top": gmao_top,
                            "pe1": np.asarray(pe1, dtype=precision).tolist(),
                            "q1": np.asarray(q1, dtype=precision).tolist(),
                            "pe2": np.asarray(pe2, dtype=precision).tolist(),
                            "qbot": np.asarray(q1[:, -1], dtype=precision).tolist(),
                        }


def frozen_splits():
    return list(cases()), list(cases(heldout=True))


def compare(rows, references, specs):
    if not (len(rows) == len(references) == len(specs)):
        raise ValueError("Case count mismatch")
    numerical, physics = [], {}
    maximum = 0.
    maximum_reference_budget_residual = 0.
    for row, reference_row, case in zip(rows, references, specs, strict=True):
        if row["id"] != case["id"] or reference_row["id"] != case["id"]:
            raise ValueError("Case identity mismatch")
        actual = np.asarray(row["candidate"], dtype="float64")
        expected = np.asarray(reference_row["values"], dtype="float64")
        if (actual.shape != expected.shape or row["dtype"] != case["precision"]
                or not np.isfinite(actual).all() or not np.isfinite(expected).all()):
            numerical.append(case["id"])
            continue
        atol, rtol = TOLERANCES[case["precision"]]
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            numerical.append(case["id"])
        failures = []
        if case["field"] == "constant" and not np.allclose(
            actual, 1.25, atol=atol, rtol=rtol
        ):
            failures.append("constant tracer not preserved")
        q1 = np.asarray(case["q1"], dtype="float64")
        if case["grid"] == "aligned" and not np.allclose(
            actual, q1, atol=atol, rtol=rtol
        ):
            failures.append("identity-grid remap changed source layers")
        if case["grid"] == "aligned":
            pe1 = np.asarray(case["pe1"], dtype="float64")
            pe2 = np.asarray(case["pe2"], dtype="float64")
            original = np.sum(np.diff(pe1, axis=1) * q1, axis=1)
            reference_budget = np.sum(np.diff(pe2, axis=1) * expected, axis=1)
            maximum_reference_budget_residual = max(
                maximum_reference_budget_residual,
                float(np.max(np.abs(reference_budget - original))),
            )
        if failures:
            physics[case["id"]] = failures
    return {
        "passed": not (numerical or physics), "cases": len(specs),
        "failed_cases": sorted(set(numerical) | set(physics)),
        "numerical_failures": numerical, "physics_failures": physics,
        "max_absolute_error": maximum, "tolerances": TOLERANCES,
        "max_reference_budget_residual": maximum_reference_budget_residual,
        "policy": "fv3-mapz-map-scalar-v1",
        "limitations": [
            "Routine-level vertical remapping; no full GEOS integration",
            "Fixed single-latitude source slice; iv 0/1, kord 6/9, qmin=0",
            "Remapped cases exercise GMAO top and bottom extension branches",
            "Pressure-weighted residual is descriptive, not an acceptance gate",
        ],
    }


class IsolatedMapScalarModel:
    source_name = "source.f90"
    name = "geos-fv3-mapz-map-scalar-study"
    policy = "fv3-mapz-map-scalar-split-v1"

    def __init__(self, *, python, python_base, site_packages):
        development, heldout = frozen_splits()
        keys = ("precision", "iv", "kord", "qmin", "pe1", "q1", "pe2", "qbot",
                "gmao_bot", "gmao_top")
        identities = [{fingerprint({k: c[k] for k in keys}) for c in split}
                      for split in (development, heldout)]
        if (identities[0] & identities[1]
                or len(identities[0]) != len(development)
                or len(identities[1]) != len(heldout)):
            raise ValueError("Overlapping or duplicated map_scalar inputs")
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
            "source_sha256": hashlib.sha256(map_scalar_reference.extract().encode()).hexdigest(),
            "upstream_file_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(map_scalar_reference.routine().encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != map_scalar_reference.extract():
            raise ValueError("Pinned map_scalar source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(), specs,
            directory / "isolated-evaluation",
            timeout=300 if seconds is None else min(seconds, 300),
            **self.runtime, build=map_scalar_reference.build, run=map_scalar_reference.run,
            verified_source=map_scalar_reference.extract, compare=compare,
            input_names=("pe1", "q1", "pe2", "qbot"),
            keyword_names=("iv", "kord", "qmin", "gmao_bot", "gmao_top"),
            kernel_name="mapz-map-scalar",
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
