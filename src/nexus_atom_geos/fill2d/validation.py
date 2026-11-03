"""Prescribed 2D tracer fields and independent parity/mass checks."""

from __future__ import annotations

import numpy as np

TOLERANCES = {"float32": (8e-6, 8e-6), "float64": (3e-12, 3e-12)}


def _halo(values):
    return np.pad(values, ((1, 1), (1, 1), (0, 0)), mode="wrap")


def cases(*, heldout=False):
    n, m, km = (7, 8, 3) if heldout else (4, 5, 2)
    rng = np.random.default_rng(78123 if heldout else 41237)
    shape = (n, m, km)
    positive = rng.uniform(0.3, 1.4, shape)
    fields = {
        "constant": np.ones(shape),
        "positive": positive,
        "single-negative": positive.copy(),
        "checkerboard": np.where(np.indices(shape[:2]).sum(axis=0)[:, :, None] % 2, -0.2, 0.8) * np.ones(shape),
        "signed-stripe": np.where(np.arange(n)[:, None, None] % 2, -0.35, 0.9) * np.ones(shape),
    }
    fields["single-negative"][n // 2, m // 2, :] = -0.3
    weights = rng.uniform(0.8, 1.7, shape)
    area = rng.uniform(0.7, 1.3, (n, m))
    for precision in TOLERANCES:
        for name, inner in fields.items():
            q = _halo(inner).astype(precision)
            delp = _halo(weights).astype(precision)
            area_halo = _halo(area[:, :, None])[:, :, 0].astype(precision)
            yield {
                "id": f"{n}x{m}x{km}-{precision}-{name}",
                "precision": precision,
                "field": name,
                "q": q.tolist(),
                "delp": delp.tolist(),
                "area": area_halo.tolist(),
            }


def compare(rows, references, specs):
    if len(rows) != len(references) or len(rows) != len(specs):
        raise ValueError("Missing or extra fill2D cases")
    failures, mass_failures, halo_failures, constant_failures = [], [], [], []
    maximum = 0.0
    for row, reference, case in zip(rows, references, specs, strict=True):
        if row["id"] != reference["id"] or row["id"] != case["id"]:
            raise ValueError("Case identity/order mismatch")
        actual = np.asarray(row["candidate"], dtype="float64")
        expected = np.asarray(reference["values"], dtype="float64")
        initial = np.asarray(case["q"], dtype="float64")
        delp = np.asarray(case["delp"], dtype="float64")
        area = np.asarray(case["area"], dtype="float64")
        atol, rtol = TOLERANCES[case["precision"]]
        if (
            actual.shape != expected.shape
            or actual.shape != initial.shape
            or row["dtype"] != case["precision"]
            or not np.isfinite(actual).all()
        ):
            failures.append(case["id"])
            continue
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        if not np.all(np.abs(actual - expected) <= atol + rtol * np.abs(expected)):
            failures.append(case["id"])
        old_mass = float(np.sum(initial[1:-1, 1:-1, :] * delp[1:-1, 1:-1, :] * area[1:-1, 1:-1, None]))
        new_mass = float(np.sum(actual[1:-1, 1:-1, :] * delp[1:-1, 1:-1, :] * area[1:-1, 1:-1, None]))
        scale = float(np.sum(np.abs(initial[1:-1, 1:-1, :]) * delp[1:-1, 1:-1, :] * area[1:-1, 1:-1, None]))
        if abs(new_mass - old_mass) > atol * initial.size + rtol * scale:
            mass_failures.append(case["id"])
        halos = np.ones(initial.shape, dtype=bool)
        halos[1:-1, 1:-1, :] = False
        if not np.allclose(actual[halos], initial[halos], atol=atol, rtol=rtol):
            halo_failures.append(case["id"])
        if case["field"] == "constant" and not np.allclose(actual, initial, atol=atol, rtol=rtol):
            constant_failures.append(case["id"])
    return {
        "passed": not (failures or mass_failures or halo_failures or constant_failures),
        "cases": len(specs),
        "failed_cases": sorted(set(failures + mass_failures + halo_failures + constant_failures)),
        "numerical_failures": failures,
        "mass_failures": mass_failures,
        "halo_failures": halo_failures,
        "constant_failures": constant_failures,
        "max_absolute_error": maximum,
        "limitations": [
            "One-tile nested=true, prepopulated one-cell periodic halo; MPI halo exchange is a no-op stub",
            "One explicit fill2D step, not full GEOS time integration or climate fidelity",
        ],
    }
