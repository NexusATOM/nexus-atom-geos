import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location(
    "results_table", ROOT / "examples/research/results_table.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_missing_exports_remain_unknown_and_tampered_evidence_is_rejected(tmp_path):
    evidence = tmp_path / "evidence"
    exported = evidence / "fillz-single-1"
    shutil.copytree(ROOT / "research_artifacts/fv3-exploratory-v1/fillz-single-1", exported)
    manifest = ROOT / "docs/fv3-study-registration.json"
    rows = module.rows(manifest, evidence)
    assert len(rows) == 8
    assert sum(row["outcome"] == "no exported result" for row in rows) == 7
    accepted = next(row for row in rows if row["outcome"] == "accepted")
    assert accepted["heldout_cases_passed"] == 14
    assert accepted["tokens"] == 14262
    (exported / "candidate.py").write_text("tampered")
    with pytest.raises(ValueError, match="hash/path"):
        module.rows(manifest, evidence)
