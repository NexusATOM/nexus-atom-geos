"""Independent source and science gates for the multi-tracer transfer target."""

from pathlib import Path

import numpy as np

from nexus_atom_geos.fillz.study import fingerprint
from nexus_atom_geos.mapz import mapn_tracer_reference, mapn_tracer_study


def test_mapn_tracer_splits_and_compiled_reference(tmp_path: Path):
    development, heldout = mapn_tracer_study.frozen_splits()
    assert len(development) == len(heldout) == 48
    assert {fingerprint(case) for case in development}.isdisjoint(
        {fingerprint(case) for case in heldout}
    )
    assert "subroutine mapn_tracer" in mapn_tracer_reference.extract()
    assert "subroutine fillz" in mapn_tracer_reference.extract()
    executables = {
        precision: mapn_tracer_reference.build(tmp_path / precision, precision=precision)
        for precision in ("float32", "float64")
    }
    fill_was_exercised = False
    for split in (development, heldout):
        rows, references = [], []
        for case in split:
            executable = executables[case["precision"]]
            values = mapn_tracer_reference.run(executable, case)
            rows.append({
                "id": case["id"], "candidate": values.tolist(),
                "dtype": case["precision"],
            })
            references.append({"id": case["id"], "values": values.tolist()})
            if case["fill"]:
                no_fill = mapn_tracer_reference.run(executable, {**case, "fill": False})
                fill_was_exercised |= bool(np.max(np.abs(values - no_fill)) > 1e-6)
        result = mapn_tracer_study.compare(rows, references, split)
        assert result["passed"] and not result["physics_failures"]
        assert result["max_reference_budget_residual"] < 1e-3
    assert fill_was_exercised


def test_mapn_tracer_comparison_rejects_missing_fill(tmp_path: Path):
    case = next(case for case in mapn_tracer_study.cases() if case["fill"])
    executable = mapn_tracer_reference.build(tmp_path, precision=case["precision"])
    expected = mapn_tracer_reference.run(executable, case)
    omitted = mapn_tracer_reference.run(executable, {**case, "fill": False})
    report = mapn_tracer_study.compare(
        [{"id": case["id"], "candidate": omitted.tolist(),
          "dtype": case["precision"]}],
        [{"id": case["id"], "values": expected.tolist()}],
        [case],
    )
    assert not report["passed"]
    assert case["id"] in report["numerical_failures"]
