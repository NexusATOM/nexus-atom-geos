import numpy as np
import pytest

from nexus_atom_geos.mapz import reference, validation
from nexus_atom_geos.mapz.study import frozen_splits


@pytest.mark.parametrize("task", ["ppm_profile", "cs_profile"])
def test_pinned_vertical_ppm_oracle_and_independent_checks(tmp_path, task):
    development, heldout = frozen_splits(task)
    assert len(development) == len(heldout) == 54
    assert {c["id"] for c in development}.isdisjoint({c["id"] for c in heldout})
    selected = [
        next(c for c in development if c["precision"] == precision and c["field"] == field)
        for precision in ("float32", "float64")
        for field in ("constant", "step")
    ]
    rows, refs = [], []
    for precision in ("float32", "float64"):
        executable = reference.build(tmp_path / precision, precision=precision, task=task)
        for case in (c for c in selected if c["precision"] == precision):
            expected = reference.run(executable, case)
            refs.append({"id": case["id"], "values": expected.tolist()})
            rows.append({"id": case["id"], "candidate": expected.tolist(), "dtype": precision})
    assert validation.compare(rows, refs, selected)["passed"]
    altered = [dict(row) for row in rows]
    altered[0] = dict(altered[0])
    wrong = np.asarray(altered[0]["candidate"])
    wrong[1, 0, 0] += 0.1
    altered[0]["candidate"] = wrong.tolist()
    report = validation.compare(altered, refs, selected)
    assert not report["passed"]
    assert selected[0]["id"] in report["numerical_failures"]
