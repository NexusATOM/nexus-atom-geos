"""Plot audited exports; unreported trials are never plotted as zero-cost failures."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from results_table import rows


def plot(manifest, evidence, output):
    plt.switch_backend("Agg")
    records = rows(manifest, evidence)
    colors = {"accepted": "#16776C", "failed/rejected": "#B95C17", "no exported result": "#E0E5ED"}
    labels = {
        "accepted": "Accepted",
        "failed/rejected": "Not accepted",
        "no exported result": "No export",
    }
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [1, 2.2]}, layout="constrained"
    )
    ax = axes[0]
    conditions = ["single", "specialist", "adversarial", "combined"]
    kernels = ["ppm", "fillz"]
    for record in records:
        x, y = conditions.index(record["condition"]), kernels.index(record["kernel"])
        ax.add_patch(plt.Rectangle((x - 0.48, y - 0.4), 0.96, 0.8, color=colors[record["outcome"]]))
        ax.text(
            x,
            y,
            labels[record["outcome"]],
            ha="center",
            va="center",
            color="black" if record["calls"] is None else "white",
            fontsize=10,
        )
    ax.set(
        xlim=(-0.5, 3.5),
        ylim=(1.5, -0.5),
        xticks=range(4),
        xticklabels=conditions,
        yticks=range(2),
        yticklabels=["PPM", "fillz"],
    )
    ax.set_title("One registered trial per kernel and configuration", loc="left", fontsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax = axes[1]
    maximum = max((record["tokens"] or 0) / 1000 for record in records)
    for i, record in enumerate(records):
        tokens = record["tokens"]
        if tokens is None:
            ax.text(
                0.5,
                i,
                "No exported result; usage unknown",
                va="center",
                fontsize=9,
                color="#555E6D",
            )
        else:
            value = tokens / 1000
            ax.barh(i, value, color=colors[record["outcome"]], height=0.65)
            ax.text(
                value + 0.5, i, f"{value:.1f}k; {record['calls']} call(s)", va="center", fontsize=9
            )
    ax.set(
        yticks=range(len(records)),
        yticklabels=[f"{r['kernel']} / {r['condition']}" for r in records],
        xlabel="Reported input + output tokens (thousands)",
        xlim=(0, maximum + 24),
    )
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Observed usage, including failed responses", loc="left", fontsize=12)
    fig.suptitle("FV3 source-to-JAX study: recorded outcomes", fontsize=16, fontweight="bold")
    fig.legend(
        handles=[Patch(color=colors[key], label=labels[key]) for key in colors],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "svg", "pdf"):
        fig.savefig(output.with_suffix("." + extension), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plot(args.manifest, args.evidence, args.output)
