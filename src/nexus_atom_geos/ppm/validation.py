"""Operator-owned cases and numerical acceptance, independent of candidate code."""

import argparse
import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .reference import build, run

ORDERS = tuple(range(1, 14)) + tuple(range(-6, 0))
TOLERANCES = {"float64": (2e-12, 2e-12), "float32": (3e-6, 3e-6)}


def _cases(n, m, quick=False, seed=1907):
    rng = np.random.default_rng(seed)
    # Same non-square physical field is transposed for y; original x and y are
    # both compiled independently, so symmetry is not substituted for an oracle.
    k = np.arange(n + 6)[:, None]
    fields = {
        "constant": np.full((n + 6, m), 2.0),
        "smooth": np.sin(k * 0.42) + np.arange(m)[None, :] * 0.13,
        "step": np.broadcast_to(np.where(k < 7, 0.0, 2.0), (n + 6, m)).copy(),
        "positive": rng.uniform(0, 2, (n + 6, m)),
        "signed": rng.uniform(-2, 2, (n + 6, m)),
        "tiny": rng.uniform(-1e-26, 1e-26, (n + 6, m)),
    }
    cour = rng.uniform(-1, 1, (n + 1, m))
    cour[0] = np.resize([-1, 0, 1], m)
    cour[-1] = np.resize([1, -0.0, -1], m)
    spacing = rng.uniform(0.5, 2, (n + 6, m))
    for precision in ("float64", "float32"):
        for axis in (0, 1):
            for nested, grid in ((True, 0), (False, 3), (False, 0)):
                for order in (2, 9) if quick else ORDERS:
                    for field, q in fields.items():

                        def cast(a, axis=axis, precision=precision):
                            return np.asarray(a if axis == 0 else a.T, dtype=precision).tolist()

                        yield dict(
                            id=f"{n}x{m}-{precision}-{axis}-{nested}-{grid}-{order}-{field}",
                            precision=precision,
                            axis=axis,
                            order=order,
                            nested=nested,
                            grid_type=grid,
                            lim_fac=1.5,
                            q=cast(q),
                            c=cast(cour),
                            spacing=cast(spacing),
                            field=field,
                        )


def cases(quick=False):
    for n, m in ((8, 3),) if quick else ((8, 3), (17, 5)):
        yield from _cases(n, m, quick)


def compare(rows, reference, specs):
    if len(rows) != len(specs) or len(reference) != len(specs):
        raise ValueError("Missing or extra cases")
    passed = True
    maximum = 0.0
    failures = []
    per_precision = {p: 0.0 for p in TOLERANCES}
    for row, oracle, case in zip(rows, reference, specs, strict=True):
        if row["id"] != case["id"] or oracle["id"] != case["id"]:
            raise ValueError("Case identity/order mismatch")
        expected = np.asarray(oracle["values"])
        actual = np.asarray(row["candidate"])
        shape = np.asarray(case["c"]).shape
        good = actual.shape == expected.shape == shape and row["dtype"] == case["precision"]
        if good:
            good = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
            if good:
                err = float(np.max(np.abs(expected - actual)))
                maximum = max(maximum, err)
                per_precision[case["precision"]] = max(per_precision[case["precision"]], err)
                atol, rtol = TOLERANCES[case["precision"]]
                good = bool(np.all(np.abs(expected - actual) <= atol + rtol * np.abs(expected)))
                if case["field"] == "constant":
                    good &= bool(np.all(np.abs(actual - 2) <= atol + rtol * 2))
        if not good:
            passed = False
            failures.append(case["id"])
    return dict(
        passed=passed,
        cases=len(specs),
        max_absolute_error=maximum,
        failed_cases=failures,
        max_error_by_precision=per_precision,
        policy="fv3-ppm-full-tile-v1",
        tolerances=TOLERANCES,
        reference="original Fortran bodies compiled with bounds checking",
        limitations=[
            "Full-tile normalized layout only",
            "No full transport conservation or GEOS science certification",
            "No GPU or gradient qualification",
            "Reviewed port; not autonomous translation success",
        ],
    )


def reference_run(directory):
    specs = json.loads((directory / "cases.json").read_text())
    binaries = {
        p: build(directory / p, source=(directory / "source.f90").read_text(), precision=p)
        for p in TOLERANCES
    }
    rows = []
    for case in specs:
        start = time.perf_counter()
        values = run(binaries[case["precision"]], case)
        rows.append(
            dict(id=case["id"], values=values.tolist(), process_seconds=time.perf_counter() - start)
        )
    (directory / "reference.json").write_text(json.dumps(rows, allow_nan=False))
    (directory / "compiler.txt").write_text(
        subprocess.check_output(["gfortran", "--version"], text=True)
    )


def candidate_run(directory):
    import jax

    module_spec = importlib.util.spec_from_file_location(
        "ppm_candidate", directory / "candidate.py"
    )
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    rows = []
    for case in json.loads((directory / "cases.json").read_text()):
        inputs = [np.array(case[k], dtype=case["precision"]) for k in ("q", "c", "spacing")]
        kwargs = {k: case[k] for k in ("axis", "order", "nested", "grid_type", "lim_fac")}
        # Validate outside timing; device transfer also excluded from steady kernel timing.
        t = time.perf_counter()
        out = module.checked_compute(*inputs, **kwargs)
        out.block_until_ready()
        first = time.perf_counter() - t
        device_inputs = [jax.device_put(a) for a in inputs]
        for a in device_inputs:
            a.block_until_ready()
        timings = []
        for _ in range(5):
            t = time.perf_counter()
            value = module.compute(*device_inputs, **kwargs)
            value.block_until_ready()
            timings.append(time.perf_counter() - t)
        rows.append(
            dict(
                id=case["id"],
                candidate=np.asarray(out).tolist(),
                dtype=str(out.dtype),
                first_call_seconds=first,
                steady_seconds=timings,
            )
        )
    (directory / "observations.json").write_text(
        json.dumps(
            dict(
                cases=rows,
                environment=dict(
                    jax=jax.__version__,
                    python=platform.python_version(),
                    devices=list(map(str, jax.devices())),
                ),
                timing_scope="first_call_seconds includes host validation/transfer and compilation on cache miss; steady_seconds are five synchronized resident-input dispatches after warmup; no speedup ratio",
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["reference", "candidate"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (reference_run if args.mode == "reference" else candidate_run)(args.directory.resolve())
