"""Disjoint GEOS vertical-profile inputs and parent-owned checks."""

import numpy as np

TOLERANCES = {"float64": (4e-11, 4e-11), "float32": (4e-5, 4e-5)}


def cases(task: str = "ppm_profile", *, heldout: bool = False):
    if task not in {"ppm_profile", "cs_profile"}:
        raise ValueError("Unknown mapz task")
    rng = np.random.default_rng(92141 if heldout else 71237)
    split = "heldout" if heldout else "development"
    im, km = (4, 11) if heldout else (3, 9)
    levels = np.arange(km)[None, :]
    columns = np.arange(im)[:, None]
    thickness = rng.uniform(0.35, 2.5, (im, km))
    for precision in TOLERANCES:
        for iv in (0, 1, -1):
            for kord in ((3, 6, 7) if task == "ppm_profile" else (7, 9, 10)):
                for field in ("constant", "smooth", "step"):
                    if field == "constant":
                        center = np.full((im, km), 1.25)
                    elif field == "smooth":
                        center = 1.0 + 0.35 * np.sin(0.8 * levels + 0.4 * columns)
                    else:
                        center = np.where(levels < km // 2, 0.12, 1.8)
                        center = np.broadcast_to(center, (im, km)).copy()
                    if iv == -1 and field != "constant":
                        center = center - 0.9
                    a4 = np.zeros((4, im, km))
                    a4[0] = center
                    yield {
                        "id": f"mapz-{task}-{split}-{precision}-{iv}-{kord}-{field}",
                        "task": task,
                        "precision": precision,
                        "iv": iv,
                        "kord": kord,
                        "field": field,
                        "a4": np.asarray(a4, dtype=precision).tolist(),
                        "delp": np.asarray(thickness, dtype=precision).tolist(),
                    }


def compare(rows, references, specs):
    if not (len(rows) == len(references) == len(specs)):
        raise ValueError("Case count mismatch")
    numerical, physics = [], {}
    maximum = 0.0
    for row, reference, case in zip(rows, references, specs, strict=True):
        if row["id"] != case["id"] or reference["id"] != case["id"]:
            raise ValueError("Case identity mismatch")
        actual = np.asarray(row["candidate"], dtype="float64")
        expected = np.asarray(reference["values"], dtype="float64")
        if (
            actual.shape != expected.shape
            or row["dtype"] != case["precision"]
            or not np.isfinite(actual).all()
            or not np.isfinite(expected).all()
        ):
            numerical.append(case["id"])
            continue
        atol, rtol = TOLERANCES[case["precision"]]
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
        if not np.all(np.abs(actual - expected) <= atol + rtol * np.abs(expected)):
            numerical.append(case["id"])
        failures = []
        before = np.asarray(case["a4"], dtype="float64")
        if not np.array_equal(actual[0], before[0]):
            failures.append("layer means changed")
        curvature = 3 * (2 * actual[0] - actual[1] - actual[2])
        if not np.allclose(actual[3], curvature, atol=atol, rtol=rtol):
            failures.append("parabolic cell mean not preserved")
        if case["field"] == "constant":
            if not np.allclose(actual[1:3], before[0][None, :, :], atol=atol, rtol=rtol):
                failures.append("constant column not preserved at edges")
            if not np.allclose(actual[3], 0, atol=atol, rtol=rtol):
                failures.append("constant column acquired curvature")
        if failures:
            physics[case["id"]] = failures
    return {
        "passed": not (numerical or physics),
        "cases": len(specs),
        "failed_cases": sorted(set(numerical) | set(physics)),
        "numerical_failures": numerical,
        "physics_failures": physics,
        "max_absolute_error": maximum,
        "tolerances": TOLERANCES,
        "policy": "fv3-mapz-ppm-profile-v1",
        "limitations": [
            "Single-column vertical reconstruction only; no full GEOS integration",
            "Pinned no-BOT_MONO branch, iv -1/0/1, task-specific qualified orders",
        ],
    }
