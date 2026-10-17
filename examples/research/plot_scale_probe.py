"""Render the sanitized offline PPM scaling result; no private oracle input."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main(summary_path: Path, output_path: Path):
    summary = json.loads(summary_path.read_text())
    if summary["schema"] != "atom-ppm-scale-offline-probe-v1":
        raise ValueError("Expected the reviewed public offline probe summary")
    ratios = summary["timing"]["conservative_ratio_by_resolution"]
    names = list(ratios)
    values = [ratios[name] for name in names]
    fig, ax = plt.subplots(figsize=(5.4, 3.0), layout="constrained")
    bars = ax.bar(names, values, color="#177f83", width=0.55)
    ax.axhline(summary["target_speedup"], color="#ad4f34", linestyle="--", label="3× goal")
    ax.set_ylim(0, 3.35)
    ax.set_ylabel("Conservative JAX speedup over baseline")
    ax.set_xlabel("Tile dimensions along reconstruction × batch axes")
    ax.set_title("Fine-tile PPM optimization: offline probe")
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.06, f"{value:.2f}×", ha="center")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.summary, args.output)
