"""Freeze the extension before any live candidate generation."""

import hashlib
import random
from pathlib import Path

from ..comparison_study import ARMS, PRECISION_CONTEXT
from ..comparison_study import specification as base_specification
from ..fillz.study import fingerprint
from .reference import TASKS, extract, routine, verified_source
from .study import frozen_splits

INTERFACES = {
    "pert_ppm": "checked_compute(a0,al,ar,*,iv). Translate original pert_ppm. Inputs NumPy vectors of equal length; output a single JAX CPU array shape (2,n), row 0 updated al, row 1 updated ar. iv=0 positive-definite branch and iv=1 standard branch; all finite real inputs including nonpositive a0. Preserve input float32/float64. No host NumPy kernel arithmetic. JAX 0.8.0, x64 enabled by harness. Preserve LGPL provenance.",
    "fill_gfs": "checked_compute(q,pe,*,q_min). Translate original fill_gfs, not fillz. q shape (im,km), pe shape (im,km+1), pe strictly decreases vertically, q_min>=0; km>=2. Return single JAX CPU array shaped like q. Preserve both sequential vertical sweeps including insufficient column mass and the original distinction q_min versus zero. kind_phys matches the selected float32/float64 reference. No host NumPy kernel arithmetic. JAX 0.8.0, x64 enabled by harness. Preserve LGPL provenance.",
    "fv_tp_2d": "checked_compute(q,*,order,cx,cy,mass_mode,mass_scale). Translate original fv_tp_2d and required xppm/yppm/pert_ppm calls. Qualified scope: uniform periodic Cartesian grid, nested=True, grid_type=3, NO damping; orders 1,5,8,10. q is NumPy (n+6,m+6), n,m>=6, including three periodic halo cells on each side. Physical cells q[3:-3,3:-3]. Spacing dxa=dya=area=ra_x=ra_y=1; crx=xfx=cx and cry=yfx=cy everywhere, |cx|+|cy|<1. lim_fac=1.5. If mass_mode=True supply original optional mfx=cx*mass_scale and mfy=cy*mass_scale, otherwise omit both. Do BOTH directional intermediate transports and original flux averaging; hord 10 uses inner order 8. Return ONE JAX CPU vector concatenating fx of shape (n+1,m) then fy of shape (n,m+1), each flattened C-order. Preserve float32/float64. No host NumPy kernel arithmetic. JAX 0.8.0, x64 enabled by harness. Preserve LGPL provenance.",
}
INTERFACES = {k: v + PRECISION_CONTEXT for k, v in INTERFACES.items()}


def specification(*, study_id, model, reasoning="medium", repeats=1):
    spec = base_specification(study_id=study_id, model=model, reasoning=reasoning, repeats=repeats)
    spec["schema"] = "atom-complexity-extension-v1"
    spec["interfaces"] = INTERFACES
    spec["kernels"] = {}
    root = Path(__file__).resolve().parents[1]
    for task in TASKS:
        dev, held = frozen_splits(task)
        source = verified_source(task)
        body = routine(source, task)
        spec["kernels"][task] = dict(
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            development_sha256=fingerprint(dev),
            heldout_sha256=fingerprint(held),
            development_cases=len(dev),
            heldout_cases=len(held),
            extraction_sha256=hashlib.sha256(extract(task).encode()).hexdigest(),
            entrypoint_lines=len(body.splitlines()),
        )
    spec["complexity_rubric"] = {
        "pert_ppm": dict(
            level="local",
            reason="Elementwise limiter; no inter-cell dependency or called numerical routine",
        ),
        "fill_gfs": dict(
            level="sequential",
            reason="Two ordered vertical sweeps; pressure-weighted transfers couple neighboring cells",
        ),
        "fv_tp_2d": dict(
            level="coupled",
            reason="Two directional intermediate transports, four PPM calls, halos, optional mass fluxes and inner/outer-order coupling",
        ),
    }
    spec["analysis"].update(
        primary="Descriptive held-out acceptance and resource use by prospectively assigned complexity; specialist team versus matched self-review",
        claim_scope="Exploratory extension: three related FV3 entrypoints, one repetition per arm; no significant superiority, complexity interaction, GEOS-wide or cross-model claim",
        selection="Tasks selected after observing the earlier comparison, before generating any extension candidate; extension analyzed separately",
        supervision="Hash-bound source inspection, at most 600 seconds within the unchanged 1800-second trial bound; supervision failures separated from numerical rejection",
        stopping="Run every registered trial once; no outcome-dependent expansion or favorable stopping; stop on external inference access/capacity failure",
    )
    spec["trials"] = []
    rng = random.Random(20261009)
    for repeat in range(1, repeats + 1):
        block = [
            dict(
                id=f"{study_id}-{task}-{arm}-{repeat}",
                kernel=task,
                condition=arm,
                repeat=repeat,
                reviewers=roles,
                candidate_limit=limit,
            )
            for task in TASKS
            for arm, (roles, limit) in ARMS.items()
        ]
        rng.shuffle(block)
        spec["trials"].extend(block)
    spec["maximum_study_calls"] = len(spec["trials"]) * 8
    for p in (root / "complexity").glob("*.py"):
        spec["evaluator_files"]["complexity/" + p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    repo = root.parents[1]
    spec["role_and_driver_files"]["examples/research/complexity_trial.py"] = hashlib.sha256(
        (repo / "examples/research/complexity_trial.py").read_bytes()
    ).hexdigest()
    return spec
