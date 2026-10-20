import copy
import os
import platform
import sys
from pathlib import Path

import pytest
from nexus_atom_hpc.sandbox import native_python

from nexus_atom_geos.fillz.isolated import evaluate
from nexus_atom_geos.fillz.study import IsolatedFillzStudyModel, frozen_splits


def test_frozen_split_rejects_renamed_duplicates_and_detaches_inputs():
    dev, held = frozen_splits()
    options = dict(
        python=Path("/runtime/python"),
        python_base=Path("/runtime"),
        site_packages=Path("/runtime/site"),
    )
    model = IsolatedFillzStudyModel(dev, held, **options)
    before = model._development
    duplicate = copy.deepcopy(dev[0])
    duplicate["id"] = "renamed"
    with pytest.raises(ValueError, match="overlap"):
        IsolatedFillzStudyModel(dev, [duplicate], **options)
    dev[0]["q"][0][0][0] = 100
    assert model._development == before
    assert model.version != IsolatedFillzStudyModel(dev, held, **options).version


@pytest.mark.skipif(
    not (
        (platform.system() == "Darwin" and os.environ.get("ATOM_TEST_MACOS_SANDBOX") == "1")
        or (platform.system() == "Linux" and os.environ.get("ATOM_TEST_LINUX_SANDBOX") == "1")
    ),
    reason="Explicit macOS/JAX/Fortran integration opt-in required",
)
@pytest.mark.asyncio
async def test_fillz_isolated_identity_and_clipping_negative_control(tmp_path):
    specs, _ = frozen_splits()
    base = Path(sys.base_prefix)
    options = dict(
        python=native_python(),
        python_base=base,
        site_packages=Path(os.environ["ATOM_JAX_SITE_PACKAGES"]),
    )
    positive = [c for c in specs if c["field"] in ("positive", "zero")]
    # Identity is correct for these no-deficit controls; not a fillz implementation.
    identity = "import jax.numpy as jnp\ndef checked_compute(q,dp): return jnp.asarray(q)"
    report = await evaluate(identity, positive, tmp_path / "identity", **options)
    assert report["passed"] and report["cases"] == 4
    clipping = (
        "import jax.numpy as jnp\ndef checked_compute(q,dp): return jnp.maximum(jnp.asarray(q),0)"
    )
    report = await evaluate(clipping, specs, tmp_path / "clipping", **options)
    assert not report["passed"] and len(report["conservation_failures"]) == 10
