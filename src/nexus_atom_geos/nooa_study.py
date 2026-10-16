"""Registration for the NOOA integration pilot, separate from the main science study."""

import hashlib
import importlib.util
from pathlib import Path

from .research_study import specification as reference_specification


def specification(*, study_id, model, reasoning="medium", repeats=2):
    if not model or not isinstance(model, str):
        raise ValueError("An explicit model is required")
    if reasoning not in {"low", "medium", "high", "xhigh", "max"}:
        raise ValueError("Unsupported reasoning setting")
    spec = reference_specification(study_id=study_id, repeats=repeats)
    spec["schema"] = "atom-nooa-integration-pilot-v1"
    spec["trials"] = [t for t in spec["trials"] if t["condition"] in {"single", "combined"}]
    # Alternate the order by repeat to reduce a simple temporal ordering confound.
    spec["trials"].sort(
        key=lambda t: (
            t["repeat"],
            t["kernel"],
            t["condition"] if t["repeat"] % 2 else t["condition"] == "combined",
        )
    )
    spec["maximum_study_calls"] = 8 * len(spec["trials"])
    spec["inference"] = {
        "runtime": "nooa-with-native-coding-model-client",
        "nooa_version": "0.0.10",
        "cli_version": "0.155.1",
        "requested_model": model,
        "reasoning": reasoning,
        "api_fallback": False,
        "dollar_cost": None,
        "prediction_attempts_per_role": 1,
    }
    spec["numerical_dependencies"] = {
        "jax": "0.8.0",
        "jaxlib": "0.8.0",
        "numpy": "2.5.3",
        "ml_dtypes": "0.6.0",
        "opt_einsum": "3.4.0",
        "scipy": "1.18.1",
    }
    spec["roles"] = {
        "generate": "RepositoryAgent.translate",
        "revise": "RepositoryAgent.translate",
        "specialist": "ValidationAgent.review_translation",
        "adversarial": "AdversarialAgent.review_translation",
    }
    spec["analysis"]["claim_scope"] = (
        "Repeated two-kernel NOOA integration pilot; not the representative GEOS science study or cross-model effectiveness evidence"
    )
    spec["analysis"]["comparison"] = (
        "NOOA single versus combined reviews; historic direct-transport study is contextual, not a randomized control"
    )
    spec["analysis"]["paired_repeats"] = (
        "Repeat numbers identify blocks, not shared random model seeds"
    )
    spec["analysis"]["primary"] = (
        "heldout acceptance per registered trial; retain every failure and report by kernel/condition"
    )
    root = Path(__file__).resolve().parents[2]
    files = [
        "src/nexus_atom_geos/nooa_translation.py",
        "src/geos_agents/agents.py",
        "src/geos_agents/models.py",
        "examples/research/nooa_trial.py",
        "examples/research/apl_trial.py",
    ]
    spec["role_and_driver_files"] = {
        f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files
    }
    modules = (
        "nexus_atom_agents.nooa_codex",
        "nexus_atom_agents.codex",
        "nexus_atom_agents.budget",
        "nexus_atom_agents.runtime",
        "nexus_atom_translation.agentic",
        "nexus_atom_translation.service",
    )
    spec["platform_files"] = {
        module: hashlib.sha256(
            Path(importlib.util.find_spec(module).origin).read_bytes()
        ).hexdigest()
        for module in modules
    }
    return spec
