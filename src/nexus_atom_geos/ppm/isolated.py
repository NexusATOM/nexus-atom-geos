"""Compatibility entry point for isolated PPM candidate evaluation."""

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
        input_names=("q", "c", "spacing"),
        keyword_names=("axis", "order", "nested", "grid_type", "lim_fac"),
        kernel_name="ppm",
        **runtime,
    )
