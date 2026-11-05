"""Disjoint inputs and independent checks for newly selected GEOS routines."""

from __future__ import annotations

import numpy as np

from .reference import TASKS

TOLERANCES = {"float32": (3e-5, 3e-5), "float64": (3e-12, 3e-12)}
INPUTS = {
    "ppm_limiters": ("dm", "a4"),
    "steepz": ("a4", "df2", "dm", "dq", "dp", "d4"),
    "copy_corners": ("q",),
}
KEYWORDS = {
    "ppm_limiters": ("lmt",),
    "steepz": (),
    "copy_corners": ("direction", "corners"),
}


def cases(task: str, *, heldout=False):
    if task not in TASKS:
        raise ValueError("Unknown new-transfer task")
    rng = np.random.default_rng((813719 if heldout else 715301) + TASKS.index(task) * 1000)
    split = "heldout" if heldout else "development"
    for precision in TOLERANCES:
        if task == "ppm_limiters":
            n = 29 if heldout else 17
            for lmt in (0, 1, 2, 3):
                for field in ("random", "flat", "curved", "threshold"):
                    dm = rng.uniform(-1.0, 1.0, n)
                    a4 = np.empty((4, n))
                    a4[0] = rng.uniform(0.1, 1.4, n)
                    a4[1] = a4[0] + rng.uniform(-0.8, 0.8, n)
                    a4[2] = a4[0] + rng.uniform(-0.8, 0.8, n)
                    a4[3] = rng.uniform(-1.5, 1.5, n)
                    if field == "flat":
                        dm[:] = 0
                        a4[1:3] = a4[0]
                        a4[3] = 0
                    elif field == "curved":
                        a4[3] = -np.abs(a4[3]) - 0.1
                    elif field == "threshold":
                        dm[::3] = 0
                        a4[3] = 0
                        a4[1, ::2] = a4[0, ::2]
                    yield {
                        "id": f"{task}-{split}-{precision}-{lmt}-{field}",
                        "task": task, "precision": precision, "field": field,
                        "lmt": lmt, "dm": np.asarray(dm, dtype=precision).tolist(),
                        "a4": np.asarray(a4, dtype=precision).tolist(),
                    }
        elif task == "steepz":
            im, km = (4, 11) if heldout else (3, 9)
            for field in ("smooth", "oscillatory", "zero_mismatch", "random"):
                dp = rng.uniform(0.5, 1.8, (im, km))
                d4 = dp + np.roll(dp, 1, axis=1)
                dm = rng.uniform(-0.4, 0.4, (im, km))
                dq = rng.uniform(-1.0, 1.0, (im, km))
                df2 = rng.uniform(-0.5, 0.5, (im, km))
                a4 = rng.uniform(-0.5, 1.5, (4, im, km))
                if field == "smooth":
                    dq = np.broadcast_to(np.linspace(-0.5, 0.5, km), (im, km)).copy()
                elif field == "oscillatory":
                    dq = np.broadcast_to((-1.) ** np.arange(km), (im, km)).copy()
                elif field == "zero_mismatch":
                    df2[:, 2:-2] = 0
                yield {
                    "id": f"{task}-{split}-{precision}-{field}",
                    "task": task, "precision": precision, "field": field,
                    **{name: np.asarray(value, dtype=precision).tolist()
                       for name, value in (("a4", a4), ("df2", df2), ("dm", dm),
                                           ("dq", dq), ("dp", dp), ("d4", d4))},
                }
        else:
            n = 9 if heldout else 7
            shape = (n + 6, n + 6)
            patterns = {
                "none": (False, False, False, False),
                "sw": (True, False, False, False),
                "se": (False, True, False, False),
                "nw": (False, False, True, False),
                "ne": (False, False, False, True),
                "all": (True, True, True, True),
            }
            for direction in (1, 2):
                for name, corners in patterns.items():
                    q = rng.uniform(-2, 2, shape)
                    q += np.arange(shape[0])[:, None] * 0.02
                    yield {
                        "id": f"{task}-{split}-{precision}-{direction}-{name}",
                        "task": task, "precision": precision, "field": name,
                        "direction": direction, "corners": corners,
                        "q": np.asarray(q, dtype=precision).tolist(),
                    }


def compare(rows, references, specs):
    if not (len(rows) == len(references) == len(specs)):
        raise ValueError("Case count mismatch")
    numerical, physical = [], {}
    maximum = 0.0
    for row, reference, case in zip(rows, references, specs, strict=True):
        if row["id"] != case["id"] or reference["id"] != case["id"]:
            raise ValueError("Case identity mismatch")
        actual = np.asarray(row["candidate"], dtype="float64")
        expected = np.asarray(reference["values"], dtype="float64")
        before = np.asarray(case["a4"] if case["task"] != "copy_corners" else case["q"],
                            dtype="float64")
        if (actual.shape != expected.shape or row["dtype"] != case["precision"] or
                not np.isfinite(actual).all() or not np.isfinite(expected).all()):
            numerical.append(case["id"])
            continue
        atol, rtol = TOLERANCES[case["precision"]]
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        if not np.allclose(actual, expected, atol=atol, rtol=rtol):
            numerical.append(case["id"])
        reasons = []
        if case["task"] == "ppm_limiters":
            if case["lmt"] == 3 and not np.array_equal(actual, before):
                reasons.append("no-op limiter mode changed the input")
            if case["lmt"] == 0:
                zero = np.asarray(case["dm"]) == 0
                if (not np.allclose(actual[1, zero], before[0, zero], atol=atol, rtol=rtol)
                        or not np.allclose(actual[2, zero], before[0, zero], atol=atol, rtol=rtol)
                        or not np.allclose(actual[3, zero], 0, atol=atol, rtol=rtol)):
                    reasons.append("zero-slope PPM flattening failed")
        elif case["task"] == "steepz":
            if not np.array_equal(actual[[0, 2, 3]], before[[0, 2, 3]]):
                reasons.append("steepening changed unrelated PPM coefficients")
            km = before.shape[2]
            if (not np.array_equal(actual[1, :, :3], before[1, :, :3]) or
                    not np.array_equal(actual[1, :, km - 2:], before[1, :, km - 2:])):
                reasons.append("steepening changed untouched boundary layers")
        else:
            if not np.array_equal(actual[3:-3, 3:-3], before[3:-3, 3:-3]):
                reasons.append("corner copying changed physical interior")
            if case["field"] == "none" and not np.array_equal(actual, before):
                reasons.append("disabled corners changed the field")
        if reasons:
            physical[case["id"]] = reasons
    return {
        "passed": not (numerical or physical), "cases": len(specs),
        "failed_cases": sorted(set(numerical) | set(physical)),
        "numerical_failures": numerical, "physics_failures": physical,
        "max_absolute_error": maximum, "tolerances": TOLERANCES,
        "policy": "fv3-new-transfer-v1",
        "limitations": [
            "Qualified routine-level GEOS inputs only; no full-model science certification",
            "Corner copying uses a square tile with three halo cells and selected corner flags",
        ],
    }
