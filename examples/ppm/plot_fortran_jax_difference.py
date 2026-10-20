"""Reproduce a slide-ready, non-geographic GEOS PPM Fortran/JAX tile comparison.

Run from the repository root with the package and plotting dependencies installed::

    PYTHONPATH=src python examples/ppm/plot_fortran_jax_difference.py

The plotted outputs are freshly computed from the registered synthetic scaling
case. No values are read from a saved image or substituted for the reference.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from nexus_atom_geos.ppm.reference import build, run
from nexus_atom_geos.ppm.scaling import cases


ROOT = Path(__file__).resolve().parents[2]
CASE_ID = "512x128-float32-0-True-0-9-smooth-scale"
CANDIDATE = ROOT / "research_artifacts/ppm-fresh-fortran-precision-20261017c/candidate.py"
OUTPUT = ROOT / "docs/presentation/ppm-fortran-jax-tile-comparison"


def main() -> None:
    case = next(item for item in cases() if item["id"] == CASE_ID)
    with tempfile.TemporaryDirectory(prefix="ppm-reference-") as tmp:
        executable = build(Path(tmp), precision=case["precision"])
        fortran = run(executable, case)

    spec = importlib.util.spec_from_file_location("ppm_experiment_candidate", CANDIDATE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load JAX candidate: {CANDIDATE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arrays = [np.asarray(case[name], dtype=case["precision"]) for name in ("q", "c", "spacing")]
    parameters = {name: case[name] for name in ("axis", "order", "nested", "grid_type", "lim_fac")}
    jax_output = np.asarray(module.checked_compute(*arrays, **parameters))
    if jax_output.shape != fortran.shape:
        raise RuntimeError(f"Shape mismatch: Fortran {fortran.shape}, JAX {jax_output.shape}")
    difference = jax_output.astype(np.float64) - fortran.astype(np.float64)
    absolute = np.abs(difference)
    passed = bool(np.allclose(fortran, jax_output, rtol=3e-6, atol=3e-6))
    if not passed:
        raise RuntimeError("Fortran/JAX comparison exceeded the registered numerical tolerance")

    maximum = float(absolute.max())
    mean = float(absolute.mean())
    nonzero = int(np.count_nonzero(absolute))
    total = int(absolute.size)
    min_nonzero = float(absolute[absolute > 0].min()) if nonzero else 0.0
    max_position = tuple(int(value) for value in np.unravel_index(absolute.argmax(), absolute.shape))

    navy = "#0b1e36"
    white = "#f7fafc"
    muted = "#a8bcd0"
    teal = "#63d8d0"
    fig = plt.figure(figsize=(16, 9), facecolor=navy)
    fig.text(0.052, 0.927, "WHAT THE TRANSLATION PRODUCED", color=teal, fontsize=13, weight="bold")
    fig.text(0.052, 0.862, "GEOS PPM: Fortran and JAX on the same tile", color=white, fontsize=29, weight="bold")
    fig.text(0.052, 0.812, "xppm · order 9 · float32 · 512 × 128 synthetic tile", color=muted, fontsize=16)

    lefts = (0.055, 0.375, 0.695)
    width = 0.25
    axes = [fig.add_axes((left, 0.34, width, 0.35), facecolor=navy) for left in lefts]
    lo = float(min(fortran.min(), jax_output.min()))
    hi = float(max(fortran.max(), jax_output.max()))
    display = [fortran.T, jax_output.T]
    for index, values in enumerate(display):
        axis = axes[index]
        image = axis.imshow(values, origin="lower", aspect="auto", interpolation="nearest", cmap="viridis", vmin=lo, vmax=hi)
        axis.set_title(("A  ·  COMPILED FORTRAN", "B  ·  TRANSLATED JAX")[index], loc="left", color=white, fontsize=14, weight="bold", pad=16)
        axis.set_xlabel("Face index", color=muted, fontsize=11, labelpad=8)
        axis.set_ylabel("Column index", color=muted, fontsize=11, labelpad=8)
        axis.tick_params(colors=muted, labelsize=10)
        for spine in axis.spines.values():
            spine.set_color("#59738b")
    common_colorbar_axis = fig.add_axes((0.055, 0.258, 0.57, 0.017))
    colorbar = fig.colorbar(image, cax=common_colorbar_axis, orientation="horizontal")
    colorbar.set_label("Flux value · shared scale for A and B", color=muted, fontsize=11, labelpad=8)
    colorbar.ax.tick_params(colors=muted, labelsize=9)
    colorbar.outline.set_edgecolor("#59738b")

    error_axis = axes[2]
    error_cmap = plt.get_cmap("magma").copy()
    error_cmap.set_bad("#21344b")
    masked = np.ma.masked_equal(absolute.T, 0.0)
    error_image = error_axis.imshow(
        masked,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        cmap=error_cmap,
        norm=LogNorm(vmin=min_nonzero, vmax=maximum) if nonzero and min_nonzero < maximum else None,
    )
    error_axis.set_title("C  ·  |JAX − FORTRAN|", loc="left", color=white, fontsize=14, weight="bold", pad=16)
    error_axis.set_xlabel("Face index", color=muted, fontsize=11, labelpad=8)
    error_axis.set_ylabel("Column index", color=muted, fontsize=11, labelpad=8)
    error_axis.tick_params(colors=muted, labelsize=10)
    for spine in error_axis.spines.values():
        spine.set_color("#59738b")
    if nonzero:
        error_axis.plot(max_position[0], max_position[1], marker="o", markersize=9, markerfacecolor="none", markeredgecolor=white, markeredgewidth=1.5)
    error_colorbar_axis = fig.add_axes((0.695, 0.258, 0.25, 0.017))
    error_colorbar = fig.colorbar(error_image, cax=error_colorbar_axis, orientation="horizontal")
    error_colorbar.set_label("Absolute difference · logarithmic scale", color=muted, fontsize=11, labelpad=8)
    error_colorbar.ax.tick_params(colors=muted, labelsize=9)
    error_colorbar.outline.set_edgecolor("#59738b")

    fig.text(0.055, 0.169, f"MAX |DIFFERENCE|   {maximum:.3e}", color=white, fontsize=19, weight="bold")
    fig.text(0.375, 0.169, f"MEAN |DIFFERENCE|   {mean:.3e}", color=white, fontsize=19, weight="bold")
    fig.text(0.695, 0.169, f"MATCHING CELLS   {(total - nonzero) / total:.1%}", color=white, fontsize=19, weight="bold")
    fig.text(0.055, 0.099, "Synthetic model tile, not an Earth map. White ring marks the largest difference. Dark cells in C have zero difference.", color=muted, fontsize=11)
    fig.text(0.055, 0.066, "Independent compiled Fortran reference · registered JAX candidate · acceptance: atol=rtol=3 × 10⁻⁶", color=muted, fontsize=11)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=160, facecolor=fig.get_facecolor())
    fig.savefig(OUTPUT.with_suffix(".svg"), facecolor=fig.get_facecolor())
    plt.close(fig)
    metadata = {
        "case_id": CASE_ID,
        "case_kind": "synthetic non-geographic model tile",
        "reference": "independently compiled pinned GEOS tp_core.F90 xppm",
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "output_shape": list(fortran.shape),
        "max_abs_difference": maximum,
        "mean_abs_difference": mean,
        "nonzero_difference_cells": nonzero,
        "total_cells": total,
        "max_difference_index": list(max_position),
        "atol": 3e-6,
        "rtol": 3e-6,
        "allclose": passed,
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
