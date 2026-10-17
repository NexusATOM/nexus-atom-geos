"""Prospective PPM translation and acceleration trial registration."""

import hashlib
from pathlib import Path

from .nooa_study import specification as nooa_specification

OBJECTIVE = (
    "Translate the pinned GEOS FV3 xppm/yppm routines to JAX while preserving "
    "all registered numerical behavior. Plan for CPU acceleration from the first "
    "proposal, then let AccelerationAgent propose one separate optimized candidate "
    "after development acceptance. Revalidate it before held-out evaluation. "
    "Expose compute(q,c,spacing,*,axis,order,nested,grid_type,lim_fac) as the "
    "resident-input JAX compute path and checked_compute as the validated API. "
    "Measure Fortran and JAX on identical resident inputs; never claim a speedup "
    "from process-launch or compilation timings."
)


def specification(*, study_id: str, model: str, reasoning: str = "medium") -> dict:
    spec = nooa_specification(study_id=study_id, model=model, reasoning=reasoning, repeats=1)
    spec["schema"] = "atom-ppm-optimization-study-v1"
    spec["trials"] = [
        {**trial, "optimization_role": "acceleration"}
        for trial in spec["trials"]
        if trial["kernel"] == "ppm" and trial["condition"] == "combined"
    ]
    spec["maximum_study_calls"] = 9
    spec["per_trial_limits"].update(calls=9, wall_seconds=1800)
    spec["optimization"] = {
        "objective": OBJECTIVE,
        "stage": "one acceleration proposal after development acceptance",
        "selection": "use optimized candidate only if it passes the same development split; otherwise retain baseline",
        "heldout_feedback": False,
        "benchmark": "paired, resident-input, warm JAX CPU and in-process compiled Fortran; report first-call separately",
        "claim_scope": "one exploratory PPM translation and optimization trial, not a measured GEOS-wide speedup",
    }
    spec["roles"]["acceleration"] = "AccelerationAgent.optimize_translation"
    spec["analysis"]["primary"] = (
        "baseline and optimized development acceptance, final held-out acceptance, "
        "then separately measured paired kernel timings"
    )
    root = Path(__file__).resolve().parents[2]
    for name in ("src/nexus_atom_geos/optimization_study.py", "examples/research/benchmark_ppm.py"):
        spec["role_and_driver_files"][name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return spec
