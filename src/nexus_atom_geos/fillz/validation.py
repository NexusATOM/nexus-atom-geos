"""Independent fillz case generation and parent-side numerical/science checks."""

import json

import numpy as np

from .reference import build, run

TOLERANCES = {"float64": (3e-12, 3e-12), "float32": (8e-6, 8e-6)}


def cases(*, heldout=False):
    im, km, nq = (3, 9, 3) if heldout else (2, 6, 2)
    rng = np.random.default_rng(4429 if heldout else 1219)
    dp = rng.uniform(0.4, 2.0, (im, km))
    positive = rng.uniform(0.2, 1.5, (im, km, nq))
    fields = {"positive": positive, "zero": np.zeros_like(positive)}
    for name, k in (("top", 0), ("interior", km // 2), ("bottom", km - 1)):
        q = positive.copy()
        q[:, k, :] = -0.1
        fields[name] = q
    # Insufficient adjacent mass, but a positive column total: exercises nonlocal fix.
    nonlocal_q = np.zeros_like(positive)
    nonlocal_q[:, 0, :] = 1
    nonlocal_q[:, km // 2, :] = -0.2
    nonlocal_q[:, -1, :] = 3
    fields["nonlocal"] = nonlocal_q
    fields["insufficient"] = -rng.uniform(0.1, 0.8, positive.shape)
    for precision in TOLERANCES:
        for name, q in fields.items():
            yield dict(
                id=f"{im}x{km}x{nq}-{precision}-{name}",
                precision=precision,
                field=name,
                q=q.astype(precision).tolist(),
                dp=dp.astype(precision).tolist(),
            )


def compare(rows, references, specs):
    if len(rows) != len(references) or len(rows) != len(specs):
        raise ValueError("Missing or extra cases")
    failures, conservation_failures, nonnegative_failures = [], [], []
    maximum = 0.0
    for row, reference, case in zip(rows, references, specs, strict=True):
        if row["id"] != case["id"] or reference["id"] != case["id"]:
            raise ValueError("Case identity/order mismatch")
        expected = np.asarray(reference["values"], dtype="float64")
        actual = np.asarray(row["candidate"], dtype="float64")
        initial = np.asarray(case["q"], dtype="float64")
        dp = np.asarray(case["dp"], dtype="float64")
        valid = (
            actual.shape == expected.shape == initial.shape and row["dtype"] == case["precision"]
        )
        valid = valid and np.isfinite(actual).all() and np.isfinite(expected).all()
        if not valid:
            failures.append(case["id"])
            continue
        atol, rtol = TOLERANCES[case["precision"]]
        error = float(np.max(np.abs(actual - expected)))
        maximum = max(maximum, error)
        if not np.all(np.abs(actual - expected) <= atol + rtol * np.abs(expected)):
            failures.append(case["id"])
        initial_mass = (initial * dp[:, :, None]).sum(axis=1)
        actual_mass = (actual * dp[:, :, None]).sum(axis=1)
        scale = (np.abs(initial) * dp[:, :, None]).sum(axis=1)
        if not np.all(np.abs(actual_mass - initial_mass) <= atol + rtol * scale):
            conservation_failures.append(case["id"])
        # The original is not guaranteed nonnegative for insufficient mass.
        if case["field"] != "insufficient" and np.min(actual) < -atol:
            nonnegative_failures.append(case["id"])
    return dict(
        passed=not (failures or conservation_failures or nonnegative_failures),
        cases=len(specs),
        failed_cases=sorted(set(failures + conservation_failures + nonnegative_failures)),
        numerical_failures=failures,
        conservation_failures=conservation_failures,
        nonnegative_failures=nonnegative_failures,
        max_absolute_error=maximum,
        policy="fv3-fillz-default-v1",
        tolerances=TOLERANCES,
        limitations=[
            "Default branch only; DEV_GFS_PHYS undefined",
            "Insufficient column mass can leave negative values in the original routine",
            "Kernel checks only; no full-model science certification",
        ],
    )


def reference_run(directory, specs):
    binaries = {p: build(directory / p, precision=p) for p in {c["precision"] for c in specs}}
    rows = [{"id": c["id"], "values": run(binaries[c["precision"]], c).tolist()} for c in specs]
    (directory / "reference.json").write_text(json.dumps(rows, allow_nan=False))
    return rows
