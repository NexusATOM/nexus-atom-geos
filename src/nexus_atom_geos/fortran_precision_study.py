"""Follow-up PPM protocol after a prospectively recorded precision failure."""

import hashlib
from pathlib import Path

from .fortran_goal_study import specification as initial_specification


def specification(
    *,
    study_id: str,
    model: str,
    reasoning: str = "medium",
    apl_demo: Path | None = None,
    api: dict | None = None,
) -> dict:
    spec = initial_specification(
        study_id=study_id, model=model, reasoning=reasoning, apl_demo=apl_demo, api=api
    )
    spec["schema"] = "atom-ppm-fresh-fortran-precision-v1"
    precision_context = (
        " The independent Fortran oracle builds float32 with default REAL and "
        "float64 with gfortran -fdefault-real-8 -fdefault-double-8. "
        "Therefore unkinded REAL parameters and literal coefficients have the "
        "active build precision: do not round constants through float32 for a "
        "float64 JAX tile. Derive all indexing and boundary formulas from the "
        "supplied Fortran source. This instruction comes from the recorded "
        "precision failure of the first study; no prior JAX candidate is supplied."
    )
    spec["optimization"]["objective"] += precision_context
    spec["trials"][0]["objective"] = spec["optimization"]["objective"]
    spec["analysis"]["comparison"] = (
        "Separate, outcome-informed follow-up to the failed 20261017a fresh run; "
        "not an independent replicate or evidence of unprompted agent success"
    )
    spec["curation"]["failure_evidence_ids"] = ["development_1", "development_2"]
    root = Path(__file__).resolve().parents[2]
    name = "src/nexus_atom_geos/fortran_precision_study.py"
    spec["role_and_driver_files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    name = "examples/research/nooa_trial.py"
    spec["role_and_driver_files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    name = "src/nexus_atom_geos/evidence_learning.py"
    spec["role_and_driver_files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return spec
