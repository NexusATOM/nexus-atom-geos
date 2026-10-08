"""Offline, immutable experiment registration. This module never invokes a model."""

import argparse
import hashlib
import json
from pathlib import Path

from .fillz.study import frozen_splits as fillz_splits
from .ppm.study import canonical, fingerprint
from .ppm.study import frozen_splits as ppm_splits

CONDITIONS = {
    "single": (),
    "specialist": ("specialist",),
    "adversarial": ("adversarial",),
    "combined": ("specialist", "adversarial"),
}


def specification(*, study_id, repeats=1, ppm_pilot=False):
    """Build a portable specification without loading reviewed target code."""
    if (
        not isinstance(study_id, str)
        or not study_id
        or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in study_id)
    ):
        raise ValueError("Study ID must use lowercase letters, numbers and hyphens")
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError("Repeats must be an integer in 1..10")
    root = Path(__file__).parent
    kernels = {}
    for name, splits, source_name in (
        ("ppm", ppm_splits(pilot=ppm_pilot), "tp_core.F90"),
        ("fillz", fillz_splits(), "fv_fill.F90"),
    ):
        dev, held = splits
        source = root / name / "upstream" / source_name
        provenance = json.loads((source.parent / "provenance.json").read_text())
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if source_hash != provenance["sha256"]:
            raise ValueError("Pinned source was modified")
        kernels[name] = {
            "source_sha256": source_hash,
            "provenance": provenance,
            "development_sha256": fingerprint(dev),
            "heldout_sha256": fingerprint(held),
            "development_cases": len(dev),
            "heldout_cases": len(held),
        }
    files = ["kernel_evaluation.py"] + [
        f"{kernel}/{module}.py"
        for kernel in kernels
        for module in ("reference", "validation", "study", "isolated")
    ]
    trials = [
        {
            "id": f"{study_id}-{kernel}-{condition}-{repeat}",
            "kernel": kernel,
            "condition": condition,
            "repeat": repeat,
            "reviewers": list(reviewers),
        }
        for repeat in range(1, repeats + 1)
        for kernel in kernels
        for condition, reviewers in CONDITIONS.items()
    ]
    return {
        "schema": "atom-translation-study-v1",
        "study_id": study_id,
        "status": "registered-not-executed",
        "inference": {
            "runtime": "native-chatgpt-codex",
            "cli_version": "0.155.1",
            "requested_model": "gpt-6-sol",
            "reasoning": "medium",
            "api_fallback": False,
            "dollar_cost": None,
        },
        "per_trial_limits": {
            "calls": 8,
            "candidates": 2,
            "wall_seconds": 600,
            "hard_token_limit": None,
            "budget_comparison": "equal ceilings; actual calls and tokens may differ",
        },
        "maximum_study_calls": 8 * len(trials),
        "ppm_scope": "pilot" if ppm_pilot else "full",
        "kernels": kernels,
        "evaluator_files": {
            file: hashlib.sha256((root / file).read_bytes()).hexdigest() for file in files
        },
        "trials": trials,
        "analysis": {
            "unit": "kernel-condition-repeat, not numerical case",
            "primary": "heldout acceptance after development acceptance",
            "failures": "retain transport, syntax, evaluation, timeout and budget failures",
            "missing": "unrun trials remain unrun, never counted as successes or failures",
            "heldout_feedback": False,
            "intervention": "record every human inspection or edit; no silent correction",
            "claim_scope": "exploratory two-kernel FV3 study; no cross-model generalization",
        },
        "execution_gates": [
            "Bind the manifest to a runner and persistent per-trial call ledgers",
            "Verify source isolation and protected-path inventory on the study host",
            "Record candidate inspection while the hard RAM limit remains unverified",
            "Use APL dispatch and retain authoritative deterministic acceptance evidence",
            "Record exact platform/GEOS commits and installed runtime versions",
        ],
    }


def freeze(path, spec):
    """Exclusive creation prevents replacing a registration after observing results."""
    payload = {"specification": spec, "sha256": fingerprint(spec)}
    with Path(path).open("x") as stream:
        stream.write(canonical(payload) + "\n")
    return payload["sha256"]


def load(path):
    payload = json.loads(Path(path).read_text())
    if (
        set(payload) != {"specification", "sha256"}
        or fingerprint(payload["specification"]) != payload["sha256"]
    ):
        raise ValueError("Study manifest integrity mismatch")
    return payload["specification"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--ppm-pilot", action="store_true")
    args = parser.parse_args()
    print(
        freeze(
            args.output,
            specification(study_id=args.study_id, repeats=args.repeats, ppm_pilot=args.ppm_pilot),
        )
    )
