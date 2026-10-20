"""Prospective from-source PPM translation with a measured Fortran speed target."""

import hashlib
import importlib.metadata
import importlib.util
from pathlib import Path

from .handoffs import digest
from .ppm.scaling import cases
from .ppm.semantics import contract as ppm_semantics_contract
from .ppm.study import fingerprint
from .profile_study import specification as profile_specification


def specification(
    *,
    study_id: str,
    model: str,
    reasoning: str = "medium",
    apl_demo: Path | None = None,
    api: dict | None = None,
) -> dict:
    # Resolve the installed source checkout, not a developer-specific sibling name.
    if apl_demo is None:
        module = importlib.util.find_spec("nexus_atom_translation")
        if module is None or module.origin is None:
            raise ValueError("Install the platform checkout or supply apl_demo explicitly")
        apl_demo = Path(module.origin).parents[2] / "examples/translation/apl_demo.py"
    apl_demo = Path(apl_demo).resolve()
    if not apl_demo.is_file():
        raise ValueError("Supply apl_demo from the platform source checkout; wheels omit examples")
    spec = profile_specification(
        study_id=study_id, model=model, reasoning=reasoning, conditions=("combined",)
    )
    spec["schema"] = "atom-ppm-fresh-fortran-goal-v1"
    spec.pop("seed_candidate", None)
    spec["per_trial_limits"].update(calls=15, candidates=2, wall_seconds=3600)
    spec["maximum_study_calls"] = 15
    spec["optimization"].update(
        objective=(
            "Start from the pinned GEOS FV3 tp_core.F90 xppm/yppm source and translate "
            "it to JAX from scratch. Do not use or copy a prior JAX candidate. "
            "Preserve the registered numerical interface, branches, precision, "
            "boundaries, and source provenance. After development validation, "
            "measure warmed resident-input JAX and independently compiled Fortran "
            "on identical CPU tiles. If the generated baseline does not meet the "
            "Fortran target, let PerformanceAgent review the measured profile and "
            "AccelerationAgent propose up to five bounded revisions. Revalidate "
            "each proposal before timing it. The target is JAX faster than Fortran "
            "by at least 1.01x on every registered 512x128 float32/float64 x/y "
            "case in each of four order-balanced timing blocks. Report the 256x64 "
            "cases separately. Never assert an unmeasured speedup or relax the "
            "numerical policy. Keep checked_compute as the validated API and "
            "compute as the resident-input JAX path."
        ),
        benchmark="same-host CPU, compiled Fortran versus warm synchronized resident-input JAX; exclude compilation, process launch and transfers from kernel timing",
        selection="development and profiling-case numerical equivalence, then minimum of all four 512x128 cases in all four paired blocks >=1.01; otherwise no performance success",
        stage="fresh RepositoryAgent translation, Validation/Adversarial review, performance profile, up to five acceleration proposals, held-out validation, then EvidenceCurator lesson",
        minimum_speedup=1.01,
        max_optimization_attempts=5,
        profiling_cases="four primary 512x128 and four diagnostic 256x64 order-9 nested CPU tiles",
        paired_runs=4,
        claim_scope="prospective from-source component demonstration; prior exploratory scale results informed case choice; no GEOS-wide or GPU performance claim",
    )
    spec["trials"][0]["objective"] = spec["optimization"]["objective"]
    spec["analysis"].update(
        primary="held-out numerical acceptance and conservative 512x128 JAX/Fortran performance gate; report every model call and every rejected candidate",
        comparison="Fresh source-to-JAX run with no seed; prior 512x128 exploratory measurement informed the registered tile choice",
        claim_scope="One component-level CPU demonstration, not a population comparison or a full-model acceleration claim",
    )
    spec["roles"]["evidence_curator"] = (
        "EvidenceCuratorAgent.propose_lesson after terminal APL translation result"
    )
    spec["curation"] = {
        "enabled": True,
        "stage_only": True,
        "maximum_calls": 1,
        "evidence_ids": ["optimization", "numerical_validation", "baseline_profile"],
    }
    spec["scale_cases_sha256"] = fingerprint(list(cases()))
    spec["semantic_contract_sha256"] = digest(ppm_semantics_contract())
    geos_root = Path(__file__).resolve().parents[2]
    for name in (
        "src/nexus_atom_geos/fortran_goal_study.py",
        "src/nexus_atom_geos/evidence_learning.py",
        "src/nexus_atom_geos/ppm/semantics.py",
        "src/nexus_atom_geos/handoffs.py",
        "src/nexus_atom_geos/nooa_translation.py",
        "examples/research/nooa_trial.py",
    ):
        spec["role_and_driver_files"][name] = hashlib.sha256(
            (geos_root / name).read_bytes()
        ).hexdigest()
    spec["evaluator_files"]["ppm/scaling.py"] = hashlib.sha256(
        (geos_root / "src/nexus_atom_geos/ppm/scaling.py").read_bytes()
    ).hexdigest()
    spec["apl_dispatch_sha256"] = hashlib.sha256(apl_demo.read_bytes()).hexdigest()
    for module in ("nexus_atom_hpc.sandbox",):
        spec["platform_files"][module] = hashlib.sha256(
            Path(importlib.util.find_spec(module).origin).read_bytes()
        ).hexdigest()
    if api is not None:
        from nexus_atom_agents.api import api_configuration

        config = api_configuration(**api)
        if config["model"] != model:
            raise ValueError("API model must match the registered model")
        spec["inference"].update(runtime="nooa-with-api", api=config)
        spec["inference"].pop("cli_version", None)
        spec["inference"]["reasoning"] = "provider-default"
        spec["inference"]["litellm_version"] = importlib.metadata.version("litellm")
        for module in ("nexus_atom_agents.api",):
            spec["platform_files"][module] = hashlib.sha256(
                Path(importlib.util.find_spec(module).origin).read_bytes()
            ).hexdigest()
    return spec
