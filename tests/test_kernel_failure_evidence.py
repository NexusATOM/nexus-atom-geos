import json
from pathlib import Path

import pytest

from nexus_atom_geos.kernel_evaluation import evaluate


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
