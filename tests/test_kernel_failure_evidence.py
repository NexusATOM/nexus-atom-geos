import json
from pathlib import Path

import pytest

from nexus_atom_geos.kernel_evaluation import _candidate_traceback, evaluate


def test_only_candidate_code_error_is_repairable(tmp_path):
    candidate = tmp_path / "candidate.py"
    prefix = f'Traceback (most recent call last):\n  File "{candidate}", line 15\n'
    assert _candidate_traceback(
        (prefix + "TypeError: jit() missing 1 required positional argument: 'fun'\n").encode(),
        candidate,
    ).startswith("TypeError:")
    assert _candidate_traceback(
        (prefix + "ModuleNotFoundError: No module named 'filelock'\n").encode(), candidate
    ) is None
    assert _candidate_traceback(
        b"Traceback (most recent call last):\n  File \"driver.py\"\nTypeError: bad driver\n",
        candidate,
    ) is None
    jax_footer = (
        "jax.errors.TracerArrayConversionError: numpy.ndarray conversion on tracer\n"
        "See https://docs.jax.dev/en/latest/errors.html#jax.errors.TracerArrayConversionError\n"
        "For simplicity, JAX has removed its internal frames from the traceback.\n"
    )
    assert _candidate_traceback((prefix + jax_footer).encode(), candidate) == (
        "jax.errors.TracerArrayConversionError: numpy.ndarray conversion on tracer"
    )


@pytest.mark.asyncio
async def test_reference_failure_recorded_and_existing_result_never_overwritten(tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError("compiler fixture failed")

    root = tmp_path / "run"
    configuration = dict(
        build=fail,
        run=None,
        verified_source=None,
        compare=None,
        input_names=("q",),
        keyword_names=(),
        kernel_name="fixture",
        python=Path("/python"),
        python_base=Path("/base"),
        site_packages=Path("/site"),
    )
    with pytest.raises(RuntimeError, match="compiler fixture"):
        await evaluate(
            "def checked_compute(q): return q",
            [{"id": "case", "precision": "float64"}],
            root,
            **configuration,
        )
    raw = (root / "manifest.json").read_bytes()
    assert json.loads(raw)["status"] == "setup_failed"
    with pytest.raises(FileExistsError):
        await evaluate("different", [{"id": "case", "precision": "float64"}], root, **configuration)
    assert (root / "manifest.json").read_bytes() == raw
