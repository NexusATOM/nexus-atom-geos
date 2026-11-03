"""Post-hoc, no-model JAX execution-mode diagnostic for the scalar study.

This is not a registered translation trial and cannot change its outcomes.
It re-evaluates two saved, safety-screened candidate sources on both frozen
case splits with and without JIT, using the independently compiled Fortran.
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

from nexus_atom_geos.fillz.study import fingerprint
from nexus_atom_geos.kernel_evaluation import evaluate
from nexus_atom_geos.mapz import scalar_reference
from nexus_atom_geos.mapz.scalar_study import cases, compare
from nexus_atom_geos.research_study import load

JIT_WRAPPER = (
    '\nimport jax as _atom_jax\n'
    'checked_compute = _atom_jax.jit(checked_compute, static_argnames=("iv", "kord"))\n'
)
DISABLE_JIT = '\nimport jax as _atom_jax\n_atom_jax.config.update("jax_disable_jit", True)\n'


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def saved_candidate(campaign: Path, study_id: str, condition: str) -> tuple[str, str]:
    root = campaign / "nooa" / f"{study_id}-scalar_profile-{condition}-1"
    summary = json.loads((root / "trial.json").read_text())
    if summary["status"] != "terminal":
        raise ValueError(f"Trial is not terminal: {condition}")
    found = list(root.glob("component/experiments/*/development-1/candidate.py"))
    if len(found) != 1:
        raise ValueError(f"Expected one initial candidate: {condition}")
    candidate = found[0]
    text = candidate.read_text()
    inspection = json.loads((candidate.parent / "inspection.json").read_text())
    if inspection["decision"] != "execute" or inspection["sha256"] != sha(text.encode()):
        raise ValueError(f"Initial candidate lacks matching safety inspection: {condition}")
    return text, sha(text.encode())


async def main(args):
    specification = load(args.registration)
    if specification["task"]["source_sha256"] != sha(scalar_reference.extract().encode()):
        raise ValueError("Pinned source differs from frozen registration")
    campaign = args.campaign.resolve(strict=True)
    baseline, baseline_sha = saved_candidate(campaign, specification["study_id"], "baseline")
    strategy, strategy_sha = saved_candidate(campaign, specification["study_id"], "strategy")
    splits = {"development": list(cases()), "heldout": list(cases(heldout=True))}
    for name, split in splits.items():
        if fingerprint(split) != specification["task"][f"{name}_sha256"]:
            raise ValueError(f"Frozen {name} cases changed")
    base = Path(sys.base_prefix)
    python = base / "Resources/Python.app/Contents/MacOS/Python"
    if not python.is_file():
        raise ValueError("Expected the same macOS Python base as the registered study")
    variants = (
        ("baseline", "eager", baseline, baseline_sha),
        ("baseline", "jitted", baseline + JIT_WRAPPER, baseline_sha),
        ("strategy", "jitted", strategy, strategy_sha),
        ("strategy", "jit-disabled", strategy + DISABLE_JIT, strategy_sha),
    )
    results = []
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for origin, mode, candidate, original_sha in variants:
        for split_name, split in splits.items():
            directory = output / f"{origin}-{mode}-{split_name}"
            report = await evaluate(
                candidate, split, directory,
                python=python, python_base=base, site_packages=args.site_packages,
                timeout=300, build=scalar_reference.build, run=scalar_reference.run,
                verified_source=scalar_reference.extract, compare=compare,
                input_names=("a4", "delp"), keyword_names=("iv", "kord", "qmin"),
                kernel_name="mapz-scalar-execution-mode-diagnostic",
            )
            results.append({
                "origin": origin,
                "mode": mode,
                "split": split_name,
                "cases": report["cases"],
                "passed": report["passed"],
                "failed_cases": report["failed_cases"],
                "max_absolute_error": report["max_absolute_error"],
                "original_candidate_sha256": original_sha,
                "evaluated_candidate_sha256": sha(candidate.encode()),
                "evaluation_sha256": sha((directory / "evaluation.json").read_bytes()),
                "manifest_sha256": sha((directory / "manifest.json").read_bytes()),
            })
    summary = {
        "schema": "atom-geos-scalar-execution-mode-diagnostic-v1",
        "claim_scope": (
            "Post-hoc execution-mode intervention on two saved candidate sources; "
            "not a registered translation trial or proof of a particular compiler operation"
        ),
        "registration_sha256": json.loads(args.registration.read_text())["sha256"],
        "source_sha256": specification["task"]["source_sha256"],
        "case_split_sha256": {
            name: specification["task"][f"{name}_sha256"] for name in splits
        },
        "jit_wrapper_sha256": sha(JIT_WRAPPER.encode()),
        "disable_jit_suffix_sha256": sha(DISABLE_JIT.encode()),
        "results": results,
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"results": len(results), "summary": str(args.summary)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
