import shutil

import numpy as np
import pytest

from nexus_atom_geos.fill2d import reference, validation


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran unavailable")
def test_pinned_fill2d_oracle_and_physical_checks(tmp_path):
    assert "subroutine fill2D" in reference.routine()
    assert reference.provenance()["revision"]
    cases = list(validation.cases()) + list(validation.cases(heldout=True))
    binaries = {
        precision: reference.build(tmp_path / precision, precision=precision)
        for precision in ("float32", "float64")
    }
    references = [
        {"id": case["id"], "values": reference.run(binaries[case["precision"]], case).tolist()}
        for case in cases
    ]
    rows = [
        {"id": r["id"], "candidate": r["values"], "dtype": c["precision"]}
        for r, c in zip(references, cases, strict=True)
    ]
    report = validation.compare(rows, references, cases)
    assert report["passed"] and report["mass_failures"] == []
    corrupted = list(rows)
    corrupted[0] = dict(corrupted[0])
    changed = np.asarray(corrupted[0]["candidate"], dtype="float64")
    changed[2, 2, 0] += 0.2
    corrupted[0]["candidate"] = changed.tolist()
    rejected = validation.compare(corrupted, references, cases)
    assert not rejected["passed"]
    assert cases[0]["id"] in rejected["mass_failures"]
