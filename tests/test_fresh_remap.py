"""Qualified Fortran source and split checks for the sequential-memory pilot."""

import numpy as np
import pytest

from nexus_atom_geos.mapz import fresh_remap


@pytest.mark.parametrize("task", fresh_remap.TASKS)
def test_fresh_remappers_have_independent_oracles_and_physical_checks(task, tmp_path):
    development, heldout = fresh_remap.frozen_splits(task)
    assert len(development) == len(heldout) == 48
    assert {c["id"] for c in development}.isdisjoint(c["id"] for c in heldout)
    binaries = {
        precision: fresh_remap.build(tmp_path / precision, task=task, precision=precision)
        for precision in fresh_remap.TOLERANCES
    }
    for split in (development, heldout):
        rows = []
        for case in split:
            value = fresh_remap.run(binaries[case["precision"]], case)
            assert np.isfinite(value).all()
            rows.append({"id": case["id"], "candidate": value.tolist(),
                         "dtype": str(value.dtype)})
        references = [{"id": r["id"], "values": r["candidate"]} for r in rows]
        assert fresh_remap.compare(rows, references, split)["passed"]
        changed = [dict(row) for row in rows]
        changed[0]["candidate"] = np.asarray(changed[0]["candidate"]).reshape(-1).tolist()
        assert not fresh_remap.compare(changed, references, split)["passed"]


def test_remap_2d_oracle_does_not_support_a_blanket_conservation_gate(tmp_path):
    binary = fresh_remap.build(tmp_path / "f64", task="remap_2d", precision="float64")
    case = next(c for c in fresh_remap.cases("remap_2d")
                if c["precision"] == "float64" and c["field"] == "smooth"
                and c["grid"] == "remapped")
    output = fresh_remap.run(binary, case).astype("float64")
    source = np.asarray(case["q1"], dtype="float64")
    pe1 = np.asarray(case["pe1"], dtype="float64")
    pe2 = np.asarray(case["pe2"], dtype="float64")
    residual = np.max(np.abs(np.sum(source * np.diff(pe1, axis=1), axis=1)
                             - np.sum(output * np.diff(pe2, axis=1), axis=1)))
    assert residual > 1.0
