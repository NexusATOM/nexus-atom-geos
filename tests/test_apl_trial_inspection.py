import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nexus_atom_translation")
module_spec = importlib.util.spec_from_file_location(
    "trial_example", Path(__file__).parents[1] / "examples/research/apl_trial.py"
)
trial = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(trial)


@pytest.mark.asyncio
@pytest.mark.parametrize("valid", [False, True])
async def test_inspection_gate_requires_exact_candidate_and_records_intervention(tmp_path, valid):
    work = tmp_path / "work"
    work.mkdir()
    candidate = work / "candidate.py"
    candidate.write_text("def checked_compute(q,dp): return q")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    record = {
        "sha256": digest if valid else "wrong",
        "decision": "execute",
        "reviewer": "fixture-operator",
        "notes": "Fixture inspection only",
    }
    (tmp_path / f"{digest}.review.json").write_text(json.dumps(record))
    calls = []

    async def evaluate(*args):
        calls.append(args)
        return {"passed": False}

    model = trial.InspectedModel(SimpleNamespace(validate_development=evaluate), tmp_path)
    backend = SimpleNamespace(output_name="candidate.py")
    if valid:
        assert await model.validate_development(work, 10, backend) == {"passed": False}
        assert json.loads((work / "inspection.json").read_text()) == record
        assert len(calls) == 1
    else:
        with pytest.raises(ValueError, match="hash-bound"):
            await model.validate_development(work, 10, backend)
        assert not calls
