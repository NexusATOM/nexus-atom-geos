"""Prospective multi-tracer GEOS remapping cases and independent checks."""

import hashlib
import json
from pathlib import Path

import numpy as np

from ..fillz import reference as fillz_reference
from ..fillz.study import canonical, fingerprint
from ..kernel_evaluation import evaluate
from . import mapn_tracer_reference, reference

TOLERANCES = {"float64": (8e-11, 8e-11), "float32": (9e-5, 9e-5)}
MASS_ATOL = {"float64": 1e-8, "float32": 2e-3}
CANDIDATE_WALL_SECONDS = 3600
CANDIDATE_CPU_SECONDS = 1800


def cases(*, heldout=False):
    rng = np.random.default_rng(803127 if heldout else 402915)
    split = "heldout" if heldout else "development"
    im, km, nq = (4, 13, 3) if heldout else (3, 11, 3)
    levels = np.arange(km)[None, :]
    columns = np.arange(im)[:, None]
    for precision in TOLERANCES:
        for field in ("constant", "smooth", "step"):
            for grid in ("aligned", "remapped"):
                for fill in (False, True):
                    for order_plan in ((6, 9, 9), (9, 6, 6)):
                        old = rng.uniform(0.6, 1.6, (im, km))
                        old /= old.sum(axis=1, keepdims=True)
                        pe1 = np.concatenate((
                            np.full((im, 1), 100.),
                            100. + 900. * np.cumsum(old, axis=1),
                        ), axis=1)
                        pe1[:, -1] = 1000.
                        if grid == "aligned":
                            pe2 = pe1.copy()
                        else:
                            new = rng.uniform(0.6, 1.6, (im, km))
                            new /= new.sum(axis=1, keepdims=True)
                            pe2 = np.concatenate((
                                np.full((im, 1), 100.),
                                100. + 900. * np.cumsum(new, axis=1),
                            ), axis=1)
                            pe2[:, -1] = 1000.
                        q1 = np.empty((im, km, nq))
                        q1[:, :, 0] = 1.25
                        if field == "constant":
                            q1[:, :, 1] = 0.75
                            q1[:, :, 2] = 0.35
                        elif field == "smooth":
                            q1[:, :, 1] = 1. + 0.25 * np.sin(
                                0.7 * levels + 0.2 * columns
                            )
                            q1[:, :, 2] = 0.55 + 0.2 * np.cos(
                                0.5 * levels + 0.3 * columns
                            )
                        else:
                            q1[:, :, 1] = np.broadcast_to(
                                np.where(levels < km // 2, 0.2, 1.6), (im, km)
                            )
                            q1[:, :, 2] = np.broadcast_to(
                                np.where(levels < km // 2, 0.1, 0.8), (im, km)
                            )
                        if fill:
                            q1[:, km // 2, 2] = -0.04
                        pe1 = np.asarray(pe1, dtype=precision)
                        pe2 = np.asarray(pe2, dtype=precision)
                        q1 = np.asarray(q1, dtype=precision)
                        dp2 = np.diff(pe2, axis=1)
                        order_label = "".join(map(str, order_plan))
                        yield {
                            "id": f"mapn-{split}-{precision}-{field}-{grid}-{int(fill)}-{order_label}",
                            "precision": precision, "field": field,
                            "grid": grid, "fill": fill, "q_min": 0.,
                            "kord": list(order_plan),
                            "pe1": pe1.tolist(), "pe2": pe2.tolist(),
                            "q1": q1.tolist(), "dp2": dp2.tolist(),
                        }


def frozen_splits():
    return list(cases()), list(cases(heldout=True))


def compare(rows, references, specs):
    if not (len(rows) == len(references) == len(specs)):
        raise ValueError("Case count mismatch")
    numerical, physics = [], {}
    maximum, maximum_reference_budget_residual = 0., 0.
    for row, reference_row, case in zip(rows, references, specs, strict=True):
        if row["id"] != case["id"] or reference_row["id"] != case["id"]:
            raise ValueError("Case identity mismatch")
        actual = np.asarray(row["candidate"], dtype="float64")
        expected = np.asarray(reference_row["values"], dtype="float64")
        q1 = np.asarray(case["q1"], dtype="float64")
        if (actual.shape != expected.shape or actual.shape != q1.shape
                or row["dtype"] != case["precision"]
                or not np.isfinite(actual).all()
                or not np.isfinite(expected).all()):
            numerical.append(case["id"])
            continue
        atol, rtol = TOLERANCES[case["precision"]]
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            numerical.append(case["id"])
        failures = []
        if not np.allclose(actual[:, :, 0], 1.25, atol=atol, rtol=rtol):
            failures.append("constant tracer changed")
        if case["grid"] == "aligned" and not case["fill"] and not np.allclose(
            actual, q1, atol=atol, rtol=rtol
        ):
            failures.append("identity-grid remap changed source tracers")
        if case["fill"] and np.min(actual) < -atol:
            failures.append("mass-conservative fill left a negative tracer")
        pe1 = np.asarray(case["pe1"], dtype=case["precision"])
        dp1 = np.diff(pe1, axis=1).astype("float64")
        dp2 = np.asarray(case["dp2"], dtype="float64")
        source_budget = np.sum(dp1[:, :, None] * q1, axis=1)
        actual_budget = np.sum(dp2[:, :, None] * actual, axis=1)
        reference_budget = np.sum(dp2[:, :, None] * expected, axis=1)
        maximum_reference_budget_residual = max(
            maximum_reference_budget_residual,
            float(np.max(np.abs(reference_budget - source_budget))),
        )
        if np.max(np.abs(actual_budget - source_budget)) > MASS_ATOL[case["precision"]]:
            failures.append("tracer mass changed")
        if failures:
            physics[case["id"]] = failures
    return {
        "passed": not (numerical or physics), "cases": len(specs),
        "failed_cases": sorted(set(numerical) | set(physics)),
        "numerical_failures": numerical, "physics_failures": physics,
        "max_absolute_error": maximum, "tolerances": TOLERANCES,
        "mass_absolute_tolerances": MASS_ATOL,
        "max_reference_budget_residual": maximum_reference_budget_residual,
        "policy": "fv3-mapz-mapn-tracer-v1",
        "limitations": [
            "Routine-level, one-latitude multi-tracer remapping; no full GEOS integration",
            "Three tracers with mixed order 6/9; q_min=0 and km=11/13",
            "Both remapping and optional mass-conservative fill are exercised",
        ],
    }


class IsolatedMapNTracerModel:
    source_name = "source.f90"
    name = "geos-fv3-mapz-mapn-tracer-study"
    policy = "fv3-mapz-mapn-tracer-split-v1"

    def __init__(self, *, python, python_base, site_packages):
        development, heldout = frozen_splits()
        keys = ("precision", "pe1", "q1", "pe2", "dp2", "kord", "q_min", "fill")
        identities = [
            {fingerprint({key: case[key] for key in keys}) for case in split}
            for split in (development, heldout)
        ]
        if (identities[0] & identities[1]
                or len(identities[0]) != len(development)
                or len(identities[1]) != len(heldout)):
            raise ValueError("Overlapping or duplicated mapn_tracer inputs")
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
            "source_sha256": hashlib.sha256(mapn_tracer_reference.extract().encode()).hexdigest(),
            "mapz_upstream_sha256": hashlib.sha256(reference.verified_source().encode()).hexdigest(),
            "fillz_upstream_sha256": hashlib.sha256(fillz_reference.verified_source().encode()).hexdigest(),
            "routine_sha256": hashlib.sha256(mapn_tracer_reference.routine().encode()).hexdigest(),
        }
        self.version = "split-v1-" + fingerprint(self.manifest)

    async def _evaluate(self, directory, seconds, backend, *, heldout):
        if (directory / self.source_name).read_text() != mapn_tracer_reference.extract():
            raise ValueError("Pinned mapn_tracer source mismatch")
        specs = json.loads(self._heldout if heldout else self._development)
        (directory / "split-manifest.json").write_text(canonical(self.manifest))
        report = await evaluate(
            (directory / backend.output_name).read_text(), specs,
            directory / "isolated-evaluation",
            timeout=CANDIDATE_WALL_SECONDS if seconds is None else min(
                seconds, CANDIDATE_WALL_SECONDS
            ),
            cpu_seconds=CANDIDATE_CPU_SECONDS,
            **self.runtime,
            build=mapn_tracer_reference.build, run=mapn_tracer_reference.run,
            verified_source=mapn_tracer_reference.extract, compare=compare,
            input_names=("pe1", "q1", "pe2", "dp2"),
            keyword_names=("kord", "q_min", "fill"),
            kernel_name="mapz-mapn-tracer",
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
