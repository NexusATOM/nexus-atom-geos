"""Isolated fillz candidate output compared by a parent-owned Fortran oracle."""

from ..kernel_evaluation import evaluate as evaluate_kernel
from .reference import build, run, verified_source
from .validation import compare


async def evaluate(candidate, specs, directory, **runtime):
    return await evaluate_kernel(
        candidate,
        specs,
        directory,
        build=build,
        run=run,
        verified_source=verified_source,
        compare=compare,
        input_names=("q", "dp"),
        keyword_names=(),
        kernel_name="fillz",
        **runtime,
    )
