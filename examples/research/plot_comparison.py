"""Plot workflow outcomes and inference effort; never infer missing results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ARMS = ("one-shot", "single-repair", "self-review", "multi-agent")
LABELS = ("One shot", "Numerical repair", "Self-review", "Specialist team")
COLORS = {
    "accepted": "#237a57",
    "heldout_rejection": "#b12a37",
    "development_rejection": "#b12a37",
    "supervision_timeout": "#c8871a",
    "execution_or_transport_failure": "#79559b",
    "candidate_execution_failure": "#9e4b25",
    "unrun": "#aaaeb4",
}
SYMBOLS = {
    "accepted": "P",
    "heldout_rejection": "N",
    "development_rejection": "N",
    "supervision_timeout": "S",
    "execution_or_transport_failure": "E",
    "candidate_execution_failure": "C",
    "unrun": "?",
}


def plot(paths, output):
    groups = []
    for path in paths:
        data = json.loads(path.read_text())
        for task in sorted(
            {row["kernel"] for row in data["trials"]},
            key=lambda name: {"fillz": 0, "ppm": 1, "pert_ppm": 2, "fill_gfs": 3, "fv_tp_2d": 4}[
                name
            ],
        ):
            groups.append((task, [r for r in data["trials"] if r["kernel"] == task]))
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(12, 1.1 * len(groups) + 2.5),
        gridspec_kw={"width_ratios": [1.1, 1]},
        layout="constrained",
    )
    labels = []
    for y, (task, rows) in enumerate(groups):
        repetitions = len({r["repeat"] for r in rows})
        labels.append(f"{task}\n{repetitions} repetition" + ("s" if repetitions > 1 else ""))
        for x, arm in enumerate(ARMS):
            selected = sorted([r for r in rows if r["condition"] == arm], key=lambda r: r["repeat"])
            for j, row in enumerate(selected):
                offset = (j - (len(selected) - 1) / 2) * 0.3
                outcome = row.get("outcome", "unrun")
                left.scatter(
                    x + offset, y, s=470, c=COLORS[outcome], marker="s", edgecolors="white"
                )
                left.text(
                    x + offset,
                    y,
                    SYMBOLS[outcome],
                    ha="center",
                    va="center",
                    color="white",
                    weight="bold",
                    fontsize=10,
                )
                if row["accepted"] is not None:
                    ypos = y + (x - 1.5) * 0.19 + (j - (len(selected) - 1) / 2) * 0.09
                    right.scatter(
                        row["reported_tokens"] / 1000,
                        ypos,
                        s=65,
                        color=plt.get_cmap("tab10")(x),
                        marker="o" if row["accepted"] else "x",
                    )
                    right.annotate(
                        str(row["consumed_calls"]) + "c",
                        (row["reported_tokens"] / 1000, ypos),
                        xytext=(5, 3),
                        textcoords="offset points",
                        fontsize=7,
                    )
    left.set_xticks(range(4), LABELS, rotation=18, ha="right")
    left.set_yticks(range(len(groups)), labels)
    left.set_xlim(-0.55, 3.55)
    left.set_ylim(len(groups) - 0.5, -0.9)
    left.set_title("A. Registered workflow outcomes", loc="left", weight="bold")
    right.set_yticks(range(len(groups)), [""] * len(groups))
    right.set_ylim(len(groups) - 0.5, -0.9)
    right.set_xlabel(
        "Reported input + output tokens (thousands)\nPoint label: physical inference calls; ×: not accepted"
    )
    right.set_title("B. Measured inference effort", loc="left", weight="bold")
    right.grid(axis="x", alpha=0.2)
    right.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=plt.get_cmap("tab10")(i), label=label)
            for i, label in enumerate(LABELS)
        ],
        fontsize=8,
        loc="upper right",
    )
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.get_layout_engine().set(rect=(0, 0.13, 1, 0.75))
    fig.suptitle(
        "FV3 Fortran → JAX: held-out acceptance and workflow cost", fontsize=15, weight="bold"
    )
    fig.text(
        0.02,
        0.005,
        "P = passed; N = numerical rejection; S = supervision timeout; C = candidate runtime failure; E = other execution/transport failure; ? = unrun.\nRelated FV3 tasks; no full-model or GPU-speedup claim. Delayed audits do not replace registered outcomes.",
        fontsize=8,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output.with_suffix("." + extension), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.analysis, args.output)
