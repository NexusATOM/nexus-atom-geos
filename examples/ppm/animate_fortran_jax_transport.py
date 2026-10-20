"""Animate a synthetic passive tracer advanced with GEOS xppm/yppm fluxes.

This is an illustrative periodic finite-volume experiment, not a GEOS model
integration. At each split transport step, independently compiled Fortran and
the translated JAX candidate advance their own tracer states from the same
initial condition. A GIF shows both states and their absolute difference.

Run from the repository root::

    PYTHONPATH=src python examples/ppm/animate_fortran_jax_transport.py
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
from PIL import Image

from nexus_atom_geos.ppm.reference import build, run


ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT / "research_artifacts/ppm-fresh-fortran-precision-20261017c/candidate.py"
OUTPUT = ROOT / "docs/presentation/ppm-fortran-jax-transport-time.gif"
STEPS = 24
NX, NY = 96, 64
COURANT = (0.35, 0.22)
ORDER = 9


def jax_candidate():
    spec = importlib.util.spec_from_file_location("ppm_time_candidate", CANDIDATE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {CANDIDATE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def initial_tracer() -> np.ndarray:
    x = np.arange(NX)[:, None]
    y = np.arange(NY)[None, :]
    return np.asarray(
        0.1
        + np.exp(-((x - 28) ** 2 / 125 + (y - 22) ** 2 / 70))
        + 0.6 * np.exp(-((x - 60) ** 2 / 80 + (y - 43) ** 2 / 110)),
        dtype=np.float32,
    )


def flux(state: np.ndarray, axis: int, executable: Path, candidate, backend: str) -> np.ndarray:
    halos = ((3, 3), (0, 0)) if axis == 0 else ((0, 0), (3, 3))
    padded = np.pad(state, halos, mode="wrap")
    shape = (NX + 1, NY) if axis == 0 else (NX, NY + 1)
    courant = np.full(shape, COURANT[axis], dtype=np.float32)
    spacing = np.ones_like(padded)
    case = {
        "precision": "float32",
        "axis": axis,
        "order": ORDER,
        "nested": True,
        "grid_type": 0,
        "lim_fac": 1.5,
        "q": padded.tolist(),
        "c": courant.tolist(),
        "spacing": spacing.tolist(),
    }
    if backend == "fortran":
        return run(executable, case)
    if backend == "jax":
        return np.asarray(
            candidate.checked_compute(
                padded,
                courant,
                spacing,
                axis=axis,
                order=ORDER,
                nested=True,
                grid_type=0,
                lim_fac=1.5,
            )
        )
    raise ValueError(f"Unknown backend: {backend}")


def advance(state: np.ndarray, face_flux: np.ndarray, axis: int) -> np.ndarray:
    increment = np.diff(face_flux, axis=axis)
    return np.asarray(state - np.float32(COURANT[axis]) * increment, dtype=np.float32)


def simulate():
    initial = initial_tracer()
    fortran_state = initial.copy()
    jax_state = initial.copy()
    states = [(fortran_state.copy(), jax_state.copy())]
    with tempfile.TemporaryDirectory(prefix="ppm-transport-") as tmp:
        executable = build(Path(tmp), precision="float32")
        candidate = jax_candidate()
        for _ in range(STEPS):
            for axis in (0, 1):
                # Both paths use identical Courant numbers and periodic halos,
                # but each advances its own state after the initial step.
                f_flux = flux(fortran_state, axis, executable, candidate, "fortran")
                j_flux = flux(jax_state, axis, executable, candidate, "jax")
                fortran_state = advance(fortran_state, f_flux, axis)
                jax_state = advance(jax_state, j_flux, axis)
            if not np.allclose(fortran_state, jax_state, atol=3e-6, rtol=3e-6):
                raise RuntimeError("The two transport states diverged beyond float32 tolerance")
            states.append((fortran_state.copy(), jax_state.copy()))
    return states


def render(states) -> dict:
    navy = "#071e30"
    white = "#eff8fc"
    muted = "#adc4d0"
    teal = "#73e0d9"
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=navy)
    fig.text(0.052, 0.929, "ATOM-TRANSLATE  /  GEOS PPM", color=teal, fontsize=15, weight="bold")
    fig.text(0.052, 0.864, "A tracer moves; two implementations agree", color=white, fontsize=29, weight="bold")
    fig.text(0.052, 0.819, "Synthetic periodic transport using translated xppm and yppm", color=muted, fontsize=16)
    axes = [fig.add_axes((left, 0.267, 0.266, 0.422), facecolor=navy) for left in (0.052, 0.367, 0.682)]
    titles = ("COMPILED FORTRAN", "TRANSLATED JAX", "|JAX − FORTRAN|")
    initial_max = max(float(state.max()) for pair in states for state in pair)
    images = []
    for index, ax in enumerate(axes):
        data = states[0][index].T if index < 2 else np.ma.masked_all((NY, NX))
        kwargs = (
            {"cmap": "viridis", "vmin": 0.08, "vmax": initial_max}
            if index < 2
            else {"cmap": "magma", "norm": LogNorm(vmin=1e-9, vmax=1e-5)}
        )
        image = ax.imshow(data, origin="lower", aspect="auto", interpolation="nearest", **kwargs)
        images.append(image)
        ax.set_title(titles[index], loc="left", color=white, fontsize=14, weight="bold", pad=16)
        ax.set_xlabel("x cell", color=muted, fontsize=11)
        ax.set_ylabel("y cell", color=muted, fontsize=11)
        ax.tick_params(colors=muted, labelsize=10)
        for spine in ax.spines.values():
            spine.set_color("#557589")
    for image, left, width, label in (
        (images[0], 0.052, 0.581, "Tracer concentration · shared scale for Fortran and JAX"),
        (images[2], 0.682, 0.266, "Absolute difference · logarithmic scale"),
    ):
        colorbar = fig.colorbar(image, cax=fig.add_axes((left, 0.181, width, 0.017)), orientation="horizontal")
        colorbar.set_label(label, color=muted, fontsize=10, labelpad=7)
        colorbar.ax.tick_params(colors=muted, labelsize=9)
        colorbar.outline.set_edgecolor("#557589")
    step_text = fig.text(0.052, 0.737, "STEP 00 / 24", color=teal, fontsize=19, weight="bold")
    error_text = fig.text(0.682, 0.737, "MAX |DIFFERENCE|  0", color=white, fontsize=14, weight="bold")
    fig.text(0.052, 0.082, "24 split steps · order 9 · float32 · 96 × 64 cells · periodic boundaries · Courant x=0.35, y=0.22", color=white, fontsize=12)
    fig.text(0.052, 0.048, "Illustrative tracer experiment; no geographic coordinates or full-GEOS dynamics. Dark difference cells are exact matches.", color=muted, fontsize=11)

    frames = []
    errors = []
    mass_drift = []
    baseline_mass = float(np.sum(states[0][0], dtype=np.float64))
    for step, (fortran, jax) in enumerate(states):
        error = np.abs(fortran.astype(np.float64) - jax.astype(np.float64))
        maximum = float(error.max())
        errors.append(maximum)
        mass_drift.append(
            [
                float(np.sum(fortran, dtype=np.float64) - baseline_mass),
                float(np.sum(jax, dtype=np.float64) - baseline_mass),
            ]
        )
        images[0].set_data(fortran.T)
        images[1].set_data(jax.T)
        images[2].set_data(np.ma.masked_equal(error.T, 0.0))
        step_text.set_text(f"STEP {step:02d} / {STEPS:02d}")
        error_text.set_text(f"MAX |DIFFERENCE|  {maximum:.2e}")
        fig.canvas.draw()
        frame = Image.frombytes("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
        frames.append(frame)
    plt.close(fig)

    palette = frames[-1].quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        OUTPUT,
        save_all=True,
        append_images=indexed[1:],
        duration=[650] + [220] * (len(indexed) - 2) + [1500],
        loop=0,
        optimize=True,
        disposal=2,
    )
    metadata = {
        "kind": "illustrative periodic passive-tracer transport; not a GEOS model integration",
        "source": "pinned tp_core.F90 xppm/yppm compiled independently",
        "candidate": str(CANDIDATE.relative_to(ROOT)),
        "shape": [NX, NY],
        "precision": "float32",
        "order": ORDER,
        "steps": STEPS,
        "courant_x_y": list(COURANT),
        "maximum_state_difference_by_step": errors,
        "mass_drift_fortran_jax_by_step": mass_drift,
        "maximum_state_difference": max(errors),
    }
    OUTPUT.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"gif": str(OUTPUT), "frames": len(frames), "maximum_state_difference": max(errors), "final_mass_drift": mass_drift[-1]}, indent=2))
    return metadata


if __name__ == "__main__":
    render(simulate())
