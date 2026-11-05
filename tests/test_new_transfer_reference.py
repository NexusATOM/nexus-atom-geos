"""New translation tasks need working oracles and nontrivial held-out cases."""

import numpy as np
import pytest

from nexus_atom_geos.fillz.study import fingerprint
from nexus_atom_geos.new_transfer import reference, study, validation


@pytest.mark.parametrize("task", reference.TASKS)
def test_pinned_oracle_and_disjoint_nontrivial_cases(task, tmp_path):
    development, heldout = study.frozen_splits(task)
    assert {fingerprint(c) for c in development}.isdisjoint(
        {fingerprint(c) for c in heldout}
    )
    assert reference.routine(task) in reference.extract(task)
    changed = 0
    for precision in validation.TOLERANCES:
        binary = reference.build(tmp_path / precision, task=task, precision=precision)
        cases = [c for c in heldout if c["precision"] == precision]
        rows, references = [], []
        for case in cases:
            actual = reference.run(binary, case)
            before = np.asarray(case["q"] if task == "copy_corners" else case["a4"])
            changed += not np.array_equal(actual, before)
            rows.append({"id": case["id"], "dtype": precision,
                         "candidate": actual.tolist()})
            references.append({"id": case["id"], "values": actual.tolist()})
        assert validation.compare(rows, references, cases)["passed"]
    assert changed > 0
