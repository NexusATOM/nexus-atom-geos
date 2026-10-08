import shutil

import numpy as np
import pytest

from nexus_atom_geos.fillz.reference import build, extract, run, verified_source
from nexus_atom_geos.fillz.validation import cases, compare, reference_run


def test_source_is_pinned_and_split_shapes_differ():
    source = verified_source()
    assert "subroutine fillz" in extract(source)
    with pytest.raises(ValueError, match="Unqualified"):
        extract(source + "\n")
    dev, held = list(cases()), list(cases(heldout=True))
    assert len(dev) == len(held) == 14
    assert not {c["id"] for c in dev} & {c["id"] for c in held}


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="Fortran reference compiler required")
def test_original_reference_conserves_mass_and_rejects_naive_clipping(tmp_path):
    for heldout in (False, True):
        specs = list(cases(heldout=heldout))
        root = tmp_path / str(heldout)
        root.mkdir()
        refs = reference_run(root, specs)
        rows = [
            {"id": r["id"], "candidate": r["values"], "dtype": c["precision"]}
            for r, c in zip(refs, specs, strict=True)
        ]
        assert compare(rows, refs, specs)["passed"]
        clipped = [
            {"id": c["id"], "candidate": np.maximum(c["q"], 0).tolist(), "dtype": c["precision"]}
            for c in specs
        ]
        report = compare(clipped, refs, specs)
        assert not report["passed"] and report["conservation_failures"]
        # Preserve original insufficient-mass behavior rather than claiming positivity.
        assert any(
            np.min(r["values"]) < 0
            for r, c in zip(refs, specs, strict=True)
            if c["field"] == "insufficient"
        )


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="Fortran reference compiler required")
def test_analytical_single_column_borrow(tmp_path):
    binary = build(tmp_path, precision="float64")
    case = {"precision": "float64", "q": [[[1.0], [-0.5], [1.0]]], "dp": [[1.0, 1.0, 1.0]]}
    np.testing.assert_array_equal(run(binary, case), [[[0.5], [0.0], [1.0]]])
