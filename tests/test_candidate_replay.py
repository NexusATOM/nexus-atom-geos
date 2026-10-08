import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "replay", ROOT / "examples/research/replay_candidate.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.asyncio
async def test_modified_export_is_rejected_before_execution(tmp_path):
    export = tmp_path / "export"
    shutil.copytree(ROOT / "research_artifacts/fv3-exploratory-v1/ppm-single-1", export)
    (export / "candidate.py").write_text("raise RuntimeError('must never run')")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="candidate hash"):
        await module.main(
            SimpleNamespace(
                manifest=ROOT / "docs/fv3-study-registration.json",
                export=export,
                output=output,
                split="heldout",
                site_packages=tmp_path,
            )
        )
    assert not output.exists()
