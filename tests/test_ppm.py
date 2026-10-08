"""Real compiled-reference qualification; JAX remains optional for ordinary users."""

import json
import shutil

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from nexus_atom_geos.ppm.kernel import checked_compute  # noqa: E402
from nexus_atom_geos.ppm.reference import build, run  # noqa: E402
from nexus_atom_geos.ppm.validation import cases, compare  # noqa: E402


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


def test_full_matrix(tmp_path):
    if not shutil.which("gfortran"):
        pytest.skip("GNU Fortran required for independent reference")
    binaries = {p: build(tmp_path / p, precision=p) for p in ("float32", "float64")}
    specs = list(cases())
    rows = []
    reference = []
    assert len(specs) == 2736
    for case in specs:
        expected = run(binaries[case["precision"]], case)
        inputs = [np.asarray(case[k], dtype=case["precision"]) for k in ("q", "c", "spacing")]
        output = checked_compute(
            *inputs, **{k: case[k] for k in ("axis", "order", "nested", "grid_type", "lim_fac")}
        )
        rows.append(
            dict(id=case["id"], candidate=np.asarray(output).tolist(), dtype=str(output.dtype))
        )
        reference.append(dict(id=case["id"], values=expected.tolist()))
    result = compare(rows, reference, specs)
    (tmp_path / "validation.json").write_text(json.dumps(result, indent=2))
    assert result["passed"], result
    # An intentionally incorrect candidate must be rejected by the same evaluator.
    rows[0]["candidate"][0][0] += 0.1
    assert not compare(rows, reference, specs)["passed"]
    rows[0]["candidate"][0][0] = float("nan")
    assert not compare(rows, reference, specs)["passed"]
    with pytest.raises(ValueError, match="Missing"):
        compare(rows[:-1], reference, specs)


@pytest.mark.parametrize(
    "change",
    [
        {"order": 0},
        {"order": 14},
        {"order": -7},
        {"axis": 2},
        {"grid_type": 4},
        {"nested": "false"},
        {"lim_fac": float("nan")},
    ],
)
def test_unsupported_configuration(change):
    args = dict(axis=0, order=9)
    args.update(change)
    with pytest.raises(ValueError):
        checked_compute(np.ones((14, 3)), np.zeros((9, 3)), np.ones((14, 3)), **args)


@pytest.mark.parametrize("bad", ["shape", "nan", "courant", "spacing", "dtype", "small"])
def test_invalid_data(bad):
    q = np.ones((14, 3))
    c = np.zeros((9, 3))
    d = np.ones_like(q)
    if bad == "shape":
        c = c[:-1]
    if bad == "nan":
        q[0, 0] = np.nan
    if bad == "courant":
        c[0, 0] = 1.01
    if bad == "spacing":
        d[0, 0] = 0
    if bad == "dtype":
        q = q.astype("float32")
    if bad == "small":
        q = q[:10]
        d = d[:10]
    with pytest.raises(ValueError):
        checked_compute(q, c, d, axis=0, order=9)


def test_no_silent_float64_downcast():
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="precision loss"):
            checked_compute(np.ones((14, 3)), np.zeros((9, 3)), np.ones((14, 3)), axis=0, order=9)


@pytest.mark.parametrize("axis", [0, 1])
def test_manufactured_periodic_update(axis):
    # Limited manufactured uniform-grid update, not fv_tp_2d science certification.
    core = np.random.default_rng(6).uniform(0, 1, (24, 4))
    q = np.pad(core, ((3, 3), (0, 0)), mode="wrap")
    c = np.full((25, 4), 0.5)
    if axis:
        q, c = q.T, c.T
    out = np.asarray(
        checked_compute(q, c, np.ones_like(q), axis=axis, order=9, grid_type=3, nested=False)
    )
    if axis:
        out = out.T
    updated = core + 0.5 * (out[:-1] - out[1:])
    assert np.allclose(updated.sum(axis=0), core.sum(axis=0), rtol=0, atol=2e-14)
    assert updated.min() >= -1e-14
