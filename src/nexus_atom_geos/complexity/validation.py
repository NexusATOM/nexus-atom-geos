"""Frozen, disjoint inputs and parent-owned numerical and physical invariants."""

import numpy as np

TOLERANCES = {"float64": (3e-12, 3e-12), "float32": (1.5e-5, 1.5e-5)}
INPUTS = {"pert_ppm": ("a0", "al", "ar"), "fill_gfs": ("q", "pe"), "fv_tp_2d": ("q",)}
KEYWORDS = {
    "pert_ppm": ("iv",),
    "fill_gfs": ("q_min",),
    "fv_tp_2d": ("order", "cx", "cy", "mass_mode", "mass_scale"),
}


def cases(task, *, heldout=False):
    rng = np.random.default_rng(71009 if heldout else 51007)
    split = "heldout" if heldout else "development"
    for precision in TOLERANCES:

        def emit(label, precision=precision, **kw):
            kw = {
                k: np.asarray(v, dtype=precision).tolist() if k in INPUTS[task] else v
                for k, v in kw.items()
            }
            return dict(
                id=f"{task}-{split}-{precision}-{label}",
                task=task,
                precision=precision,
                field=label,
                **kw,
            )

        if task == "pert_ppm":
            n = 73 if heldout else 47
            for iv in (0, 1):
                for field in ("random", "positive", "flat", "extreme"):
                    a0 = rng.uniform(-0.2, 2, n)
                    al = rng.uniform(-3, 3, n)
                    ar = rng.uniform(-3, 3, n)
                    if field == "positive":
                        a0 = np.abs(a0)
                    if field == "flat":
                        al[:] = 0
                        ar[:] = 0
                    if field == "extreme":
                        a0[: n // 2] = 0
                        al *= 20
                        ar *= 20
                    yield emit(f"{iv}-{field}", a0=a0, al=al, ar=ar, iv=iv)
        elif task == "fill_gfs":
            im, km = (3, 11) if heldout else (2, 7)
            dp = rng.uniform(0.3, 2, (im, km))
            pe = np.concatenate(
                [np.cumsum(dp[:, ::-1], axis=1)[:, ::-1], np.zeros((im, 1))], axis=1
            )
            positive = rng.uniform(0.2, 1.3, (im, km))
            for q_min in (0.0, 0.05):
                for field in ("positive", "bottom", "top", "cascade", "insufficient"):
                    q = positive.copy()
                    if field == "bottom":
                        q[:, 0] = -0.4
                    if field == "top":
                        q[:, -1] = -0.4
                    if field == "cascade":
                        q[:, :-1] = -0.03
                        q[:, -1] = 3
                    if field == "insufficient":
                        q = -q
                    yield emit(f"{q_min}-{field}", q=q, pe=pe, q_min=q_min)
        elif task == "fv_tp_2d":
            n, m = (9, 7) if heldout else (6, 8)
            x = np.arange(n)[:, None] / n
            y = np.arange(m)[None, :] / m
            fields = {
                "constant": np.full((n, m), 1.25),
                "smooth": 1 + 0.2 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y),
                "discontinuous": np.where((x < 0.5) & (y < 0.5), 1.0, 0.1),
                "random": rng.uniform(0.1, 1.5, (n, m)),
            }
            # Positive and mixed-sign directions, both optional-flux branches,
            # orders including nested inner-order 8 / outer-order 10 coupling.
            for order in (1, 5, 8, 10):
                for direction, (cx, cy) in enumerate(
                    ((0.2, 0.15), (-0.3, 0.1)) if not heldout else ((0.17, -0.23), (-0.11, -0.29))
                ):
                    for mass_mode in (False, True):
                        for field, q in fields.items():
                            yield emit(
                                f"{order}-{direction}-{int(mass_mode)}-{field}",
                                q=np.pad(q, 3, mode="wrap"),
                                order=order,
                                cx=cx,
                                cy=cy,
                                mass_mode=mass_mode,
                                mass_scale=0.7 if mass_mode else 1.0,
                            )
        else:
            raise ValueError("Unknown task")


def physics_failures(actual, case, atol, rtol):
    task = case["task"]
    failures = []
    if task == "pert_ppm":
        a0 = np.asarray(case["a0"])
        al, ar = actual
        if case["iv"] == 0:
            mask = a0 <= 0
            if not (np.all(np.abs(al[mask]) <= atol) and np.all(np.abs(ar[mask]) <= atol)):
                failures.append("nonpositive-cell flattening")
        else:
            if np.any(al * ar > atol):
                failures.append("opposite-signed perturbations")
        if case["field"].endswith("flat") and np.any(np.abs(actual) > atol):
            failures.append("flat preservation")
    elif task == "fill_gfs":
        q = np.asarray(case["q"])
        pe = np.asarray(case["pe"])
        dp = pe[:, :-1] - pe[:, 1:]
        delta = np.sum((actual - q) * dp, axis=1)
        scale = np.sum(np.abs(q) * dp, axis=1)
        if np.any(np.abs(delta) > atol + rtol * scale):
            failures.append("column mass conservation")
        # No positivity assertion for impossible/insufficient-mass inputs.
    else:
        q = np.asarray(case["q"])
        n, m = (s - 6 for s in q.shape)
        cut = (n + 1) * m
        fx = actual[:cut].reshape(n + 1, m)
        fy = actual[cut:].reshape(n, m + 1)
        if not np.allclose(fx[0], fx[-1], atol=atol, rtol=rtol) or not np.allclose(
            fy[:, 0], fy[:, -1], atol=atol, rtol=rtol
        ):
            failures.append("periodic flux continuity")
        before = q[3:-3, 3:-3]
        after = before - np.diff(fx, axis=0) - np.diff(fy, axis=1)
        if abs(after.sum() - before.sum()) > atol + rtol * np.abs(before).sum():
            failures.append("global mass conservation")
        if case["field"].endswith("constant") and not np.allclose(
            after, before, atol=atol, rtol=rtol
        ):
            failures.append("constant-field preservation")
    return failures


def compare(rows, references, specs):
    if not (len(rows) == len(references) == len(specs)):
        raise ValueError("Case count mismatch")
    numerical = []
    physics = {}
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
        reasons = physics_failures(actual, case, atol, rtol)
        if reasons:
            physics[case["id"]] = reasons
    return dict(
        passed=not (numerical or physics),
        cases=len(specs),
        failed_cases=sorted(set(numerical) | set(physics)),
        numerical_failures=numerical,
        physics_failures=physics,
        max_absolute_error=maximum,
        tolerances=TOLERANCES,
        policy="fv3-complexity-v1",
        limitations=[
            "Qualified routine-level inputs only; no full-model science certification",
            "fv_tp_2d: periodic uniform Cartesian geometry, nested=true, grid_type=3, no damping, orders 1/5/8/10",
            "Tasks share FV3 source families and are not independent Earth-system models",
        ],
    )
