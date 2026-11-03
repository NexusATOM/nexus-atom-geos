"""A distinct GEOS scalar-profile source and frozen numerical split."""

import hashlib

import numpy as np

from nexus_atom_geos.mapz import scalar_reference, scalar_study


def test_scalar_source_is_distinct_and_split_is_disjoint():
    source = scalar_reference.extract()
    assert "subroutine scalar_profile" in source
    assert "subroutine cs_limiters" in source
    development, heldout = scalar_study.frozen_splits()
    assert len(development) == len(heldout) == 54
    assert {c["id"] for c in development}.isdisjoint({c["id"] for c in heldout})
    assert hashlib.sha256(str(development).encode()).hexdigest() != hashlib.sha256(
        str(heldout).encode()
    ).hexdigest()


def test_compiled_scalar_oracle_preserves_independent_invariants(tmp_path):
    cases = list(scalar_study.cases())
    for precision in ("float32", "float64"):
        executable = scalar_reference.build(tmp_path / precision, precision=precision)
        for case in cases:
            if case["precision"] != precision:
                continue
            actual = scalar_reference.run(executable, case)
            before = np.asarray(case["a4"], dtype=precision)
            assert np.array_equal(actual[0], before[0])
            assert np.allclose(
                actual[3], 3 * (2 * actual[0] - actual[1] - actual[2]),
                atol=4e-5 if precision == "float32" else 4e-11,
                rtol=4e-5 if precision == "float32" else 4e-11,
            )
