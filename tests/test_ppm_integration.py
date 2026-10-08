import json
from types import SimpleNamespace

import pytest

from nexus_atom_geos.ppm.integration import FV3PPMModel, PPMJaxBackend


@pytest.mark.asyncio
async def test_candidate_cannot_overwrite_reference(tmp_path, monkeypatch):
    from nexus_atom_geos.ppm import integration

    class Scheduler:
        async def run(self, spec):
            if spec.output_directory.name == "reference":
                (tmp_path / "reference.json").write_text(json.dumps([{"id": "original"}]))
            else:
                (tmp_path / "reference.json").write_text("[]")
            return None, SimpleNamespace(state="succeeded")

    monkeypatch.setattr(integration, "LocalScheduler", Scheduler)
    monkeypatch.setattr(integration, "cases", lambda: [])
    with pytest.raises(ValueError, match="Reference evidence changed"):
        await FV3PPMModel().validate(tmp_path, 30, PPMJaxBackend())
