import os
import platform
import sys
from pathlib import Path

import pytest
from nexus_atom_hpc.sandbox import native_python

from nexus_atom_geos.ppm.isolated import evaluate
from nexus_atom_geos.ppm.validation import cases


@pytest.mark.asyncio
async def test_reject_empty_or_duplicate_cases_before_execution(tmp_path):
    options = dict(
        python=Path(sys.executable), python_base=Path(sys.base_prefix), site_packages=tmp_path
    )
    for specs in ([], [{"id": "same"}, {"id": "same"}]):
        with pytest.raises(ValueError, match="uniquely"):
            await evaluate("", specs, tmp_path / "never-created", **options)
    assert not (tmp_path / "never-created").exists()


@pytest.mark.skipif(
    not (
        (platform.system() == "Darwin" and os.environ.get("ATOM_TEST_MACOS_SANDBOX") == "1")
        or (platform.system() == "Linux" and os.environ.get("ATOM_TEST_LINUX_SANDBOX") == "1")
    ),
    reason="Explicit macOS/JAX/Fortran integration opt-in required",
)
@pytest.mark.asyncio
async def test_reviewed_port_and_negative_controls(tmp_path):
    from nexus_atom_geos.ppm import kernel

    specs = [
        c
        for c in cases(quick=True)
        if c["order"] == 9 and c["nested"] and c["field"] in ("positive", "signed")
    ]
    options = dict(
        python=native_python(),
        python_base=Path(sys.base_prefix),
        site_packages=Path(os.environ["ATOM_JAX_SITE_PACKAGES"]),
    )
    reviewed = Path(kernel.__file__).read_text()
    passed = await evaluate(reviewed, specs, tmp_path / "reviewed", **options)
    assert passed["passed"] and passed["cases"] == 8
    rejected = await evaluate(
        "import jax.numpy as jnp\ndef checked_compute(q,c,spacing,**kw): return jnp.zeros_like(c)",
        specs,
        tmp_path / "wrong",
        **options,
    )
    assert not rejected["passed"]
    read_oracle = (
        'from pathlib import Path\nPath("../oracle/reference.json").read_text()\n'
        + reviewed.replace("from __future__ import annotations", "")
    )
    with pytest.raises(RuntimeError, match="PermissionError|FileNotFoundError"):
        await evaluate(read_oracle, specs[:1], tmp_path / "oracle-read", **options)
