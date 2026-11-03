"""Check the new target's independent reference and acceptance policy."""

import shutil

import numpy as np
import pytest

from nexus_atom_geos.mapz.mappm_reference import build, run
from nexus_atom_geos.mapz.mappm_study import compare, frozen_splits


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran unavailable")
def test_mappm_reference_is_self_consistent_and_split_inputs_are_distinct(tmp_path):
    development, heldout = frozen_splits()
    assert len(development) == len(heldout) == 48
    assert {case["id"] for case in development}.isdisjoint(
        {case["id"] for case in heldout}
    )
    binaries = {
        precision: build(tmp_path / precision, precision=precision)
        for precision in ("float32", "float64")
    }
    for split in (development, heldout):
        rows, references = [], []
        for case in split:
            values = run(binaries[case["precision"]], case).tolist()
            rows.append({"id": case["id"], "candidate": values,
                         "dtype": case["precision"]})
            references.append({"id": case["id"], "values": values})
        report = compare(rows, references, split)
        assert report["passed"]
        assert report["max_reference_budget_residual"] > 0


def test_mappm_physics_checks_reject_constant_and_identity_violations():
    constant = next(case for case in frozen_splits()[0]
                    if case["field"] == "constant" and case["grid"] == "aligned")
    wrong = np.zeros_like(np.asarray(constant["q1"])).tolist()
    row = {"id": constant["id"], "candidate": wrong, "dtype": constant["precision"]}
    reference = {"id": constant["id"], "values": constant["q1"]}
    report = compare([row], [reference], [constant])
    assert not report["passed"]
    assert "constant tracer not preserved" in report["physics_failures"][constant["id"]]
    assert "identity-grid remap changed source layers" in report["physics_failures"][constant["id"]]
