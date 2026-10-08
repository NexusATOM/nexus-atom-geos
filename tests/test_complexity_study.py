"""Qualify the original-source oracle and independent invariants before inference."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from nexus_atom_geos.complexity import reference, study, validation


@pytest.mark.parametrize("task", reference.TASKS)
def test_split_isolation_and_shapes(task, tmp_path):
    model = study.IsolatedComplexityModel(
        task, python=Path("/usr/bin/python3"), python_base=Path("/usr"), site_packages=tmp_path
    )
    assert model.manifest["development_sha256"] != model.manifest["heldout_sha256"]
    dev, held = study.frozen_splits(task)
    assert not {c["id"] for c in dev} & {c["id"] for c in held}
    key = validation.INPUTS[task][0]
    assert np.asarray(dev[0][key]).shape != np.asarray(held[0][key]).shape


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="Fortran compiler required")
@pytest.mark.parametrize("task", reference.TASKS)
def test_reference_physics_and_negative_controls(task, tmp_path):
    binaries = {
        p: reference.build(tmp_path / task / p, task=task, precision=p)
        for p in validation.TOLERANCES
    }
    for cases in study.frozen_splits(task):
        refs = [
            dict(id=c["id"], values=reference.run(binaries[c["precision"]], c).tolist())
            for c in cases
        ]
        rows = [
            dict(id=c["id"], candidate=r["values"], dtype=c["precision"])
            for c, r in zip(cases, refs, strict=True)
        ]
        assert validation.compare(rows, refs, cases)["passed"]
        corrupted = [
            {**row, "candidate": (np.asarray(row["candidate"]) + 1).tolist()} for row in rows
        ]
        assert not validation.compare(corrupted, refs, cases)["passed"]
        # Even a corrupted shared oracle cannot mask violations of these independent invariants.
        bogus_refs = [dict(id=r["id"], values=r["candidate"]) for r in corrupted]
        physics = validation.compare(corrupted, bogus_refs, cases)
        if task in ("pert_ppm", "fill_gfs"):
            assert physics["physics_failures"]
        else:
            # A constant flux offset conserves mass: disrupt ONE periodic face instead.
            for row in corrupted:
                row["candidate"][0] += 1
            bogus_refs = [dict(id=r["id"], values=r["candidate"]) for r in corrupted]
            assert validation.compare(corrupted, bogus_refs, cases)["physics_failures"]


def test_extracted_routine_bodies_unchanged():
    for task in reference.TASKS:
        source = reference.verified_source(task)
        assert reference.routine(source, task) in reference.extract(task)
    combined = reference.extract("fv_tp_2d")
    for name in ("xppm", "yppm", "pert_ppm", "copy_corners"):
        assert reference.routine(reference.verified_source("fv_tp_2d"), name) in combined
    assert "error stop 'Damping is outside" in combined
