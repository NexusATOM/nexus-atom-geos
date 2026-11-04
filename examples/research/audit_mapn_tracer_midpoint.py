"""Development-only counterexample for midpoint and local-clipping shortcuts.

This deterministic audit is not a generated translation or a registered trial.
It never reads the held-out split.
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from nexus_atom_geos.mapz import mapn_tracer_reference
from nexus_atom_geos.mapz.mapn_tracer_study import IsolatedMapNTracerModel

MIDPOINT_SOURCE = """import jax.numpy as jnp

def checked_compute(pe1, q1, pe2, dp2, kord, q_min, fill):
    pe1 = jnp.asarray(pe1)
    q1 = jnp.asarray(q1)
    pe2 = jnp.asarray(pe2)
    midpoint = (pe2[:, :-1] + pe2[:, 1:]) * jnp.asarray(0.5, dtype=pe2.dtype)
    layer = jnp.sum(midpoint[:, :, None] >= pe1[:, None, 1:], axis=-1)
    layer = jnp.clip(layer, 0, q1.shape[1] - 1)
    picked = jnp.take_along_axis(q1, layer[:, :, None], axis=1)
    return jnp.maximum(picked, jnp.asarray(q_min, dtype=q1.dtype)) if fill else picked
"""


async def audit(args) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    source = mapn_tracer_reference.extract().encode()
    candidate = MIDPOINT_SOURCE.encode()
    (args.output / "source.f90").write_bytes(source)
    (args.output / "candidate.py").write_bytes(candidate)
    model = IsolatedMapNTracerModel(
        python=args.python, python_base=args.python_base,
        site_packages=args.site_packages,
    )
    report = await model.validate_development(
        args.output, None, SimpleNamespace(output_name="candidate.py")
    )
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if report["passed"]:
        raise AssertionError("The midpoint counterexample unexpectedly passed")
    summary = {
        "schema": "atom-geos-mapn_tracer-midpoint-audit-v1",
        "scope": "pre-study deterministic negative control; development split only",
        "model_generated": False,
        "registered_trial": False,
        "candidate_sha256": hashlib.sha256(candidate).hexdigest(),
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "development_sha256": model.manifest["development_sha256"],
        "validation_sha256": hashlib.sha256(
            (args.output / "validation.json").read_bytes()
        ).hexdigest(),
        "passed": report["passed"],
        "cases": report["cases"],
        "numerical_failure_count": len(report["numerical_failures"]),
        "physics_failure_count": len(report["physics_failures"]),
        "max_absolute_error": report["max_absolute_error"],
    }
    with args.summary.open("x") as stream:
        stream.write(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--python-base", type=Path, required=True)
    parser.add_argument("--site-packages", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    asyncio.run(audit(parser.parse_args()))
