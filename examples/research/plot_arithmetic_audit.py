"""Plot the largest held-out flux discrepancy in a controlled arithmetic audit."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(args):
    reports = json.loads((args.audit / "audit.json").read_text())
    control_dir = args.audit / "control/heldout/isolated-evaluation"
    changed_dir = args.audit / "factored/heldout/isolated-evaluation"
    specs = json.loads((control_dir / "cases.json").read_text())
    control = json.loads((control_dir / "candidate.stdout").read_text())["cases"]
    changed = json.loads((changed_dir / "candidate.stdout").read_text())["cases"]
    assert len(specs) == len(control) == len(changed)
    differences = []
    for case, a, b in zip(specs, control, changed, strict=True):
        assert case["id"] == a["id"] == b["id"]
        differences.append(
            np.asarray(b["candidate"], dtype=float) - np.asarray(a["candidate"], dtype=float)
        )
    index = int(np.argmax([np.max(np.abs(d)) for d in differences]))
    case = specs[index]
    delta = differences[index]
    q = np.asarray(case["q"])[3:-3, 3:-3]
    n, m = q.shape
    cut = (n + 1) * m
    dx, dy = delta[:cut].reshape(n + 1, m), delta[cut:].reshape(n, m + 1)
    limit = float(np.max(np.abs(delta)))
    mass_change = float(np.sum(-np.diff(dx, axis=0) - np.diff(dy, axis=1)))
    derived = dict(
        selection="Largest absolute flux discrepancy across all frozen held-out cases; first in case order breaks ties",
        case_id=case["id"],
        precision=case["precision"],
        order=case["order"],
        cx=case["cx"],
        cy=case["cy"],
        initial_scalar=q.tolist(),
        delta_x_flux=dx.tolist(),
        delta_y_flux=dy.tolist(),
        maximum_absolute_flux_difference=limit,
        difference_in_global_scalar_increment=mass_change,
        manifest=reports["manifest"],
        input_artifact_sha256={
            str(p.relative_to(args.audit)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                control_dir / "cases.json",
                control_dir / "candidate.stdout",
                changed_dir / "candidate.stdout",
            )
        },
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(derived, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    im = axes[0].imshow(q.T, origin="lower", cmap="viridis", aspect="equal")
    fig.colorbar(im, ax=axes[0], shrink=0.8, label="Initial scalar")
    axes[0].set_title("A. Discontinuous periodic field", loc="left", fontsize=10)
    for ax, field, label in zip(
        axes[1:], (dx, dy), ("B. Change in x flux", "C. Change in y flux"), strict=True
    ):
        im = ax.imshow(
            field.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="equal"
        )
        ax.set_title(label, loc="left", fontsize=10)
    fig.colorbar(im, ax=axes[1:], shrink=0.8, label="Factored − source-order flux")
    for ax in axes:
        ax.set_xlabel("x index")
        ax.set_ylabel("y index")
    fig.suptitle("Conservation can pass while local transport changes", fontsize=14, weight="bold")
    fig.get_layout_engine().set(rect=(0, 0.12, 1, 0.78))
    fig.text(
        0.02,
        0.015,
        f"Controlled two-expression mutation; {case['precision']}, order {case['order']}. Max |Δ flux| = {limit:.3g}; global increment difference = {mass_change:.2g}.\nPeriodic Cartesian routine test; no new physical parameterization or full-model climate claim.",
        fontsize=8,
    )
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.output.with_suffix("." + suffix), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
