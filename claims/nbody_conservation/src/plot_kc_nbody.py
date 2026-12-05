"""Render the Table 20/23 comparisons and seed-42 controls from offline CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_kc import ARM_SPECS, SYSTEMS

ARMS = tuple(ARM_SPECS)
LABELS = [ARM_SPECS[arm]["paper_label"] for arm in ARMS]
COLORS = ("#4666a0", "#51a089", "#925eab", "#bd8034", "#75838c", "#b73925")
LABEL_OFFSET = {
    "level_b": (5, 8), "level_c": (5, -10), "free": (5, 5),
    "lru": (5, -10), "kc_fd": (5, 7), "kc": (-5, 5),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def positive(row: dict[str, str], name: str) -> float:
    value = float(row[name]) if row[name] else np.nan
    return value if value > 0 else np.nan


def plot_primary(directory: Path) -> None:
    rows = {(r["system"], r["arm_key"]): r for r in read_csv(directory / "kc_nbody_summary.csv")}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), layout="constrained",
                             gridspec_kw={"height_ratios": (1.3, 1)})
    for column, system in enumerate(SYSTEMS):
        top, bottom = axes[:, column]
        top.set(title=system.title(), xscale="log", yscale="log", xlabel="Position MSE at frame 40")
        bottom.set(yscale="log", xticks=range(len(ARMS)), xticklabels=LABELS)
        for i, (arm, label, color) in enumerate(zip(ARMS, LABELS, COLORS)):
            row = rows[system, arm]
            x = positive(row, "p1_pos_mse_geom_mean")
            y = positive(row, "linmom_drift_geom_mean")
            if arm == "level_b":
                top.scatter(x, y, s=52, facecolors="none", edgecolors=color, linewidth=1.15, zorder=4)
            else:
                top.scatter(x, y, s=31, color=color, zorder=3)
            top.annotate(label, (x, y), xytext=LABEL_OFFSET[arm],
                         ha="right" if arm == "kc" else "left", textcoords="offset points",
                         fontsize=8, color=color)
            bottom.scatter(i, positive(row, "com_drift_geom_mean"), color=color, s=37, zorder=3)
        top.margins(x=0.20, y=0.13)
    axes[0, 0].set_ylabel("Linear momentum drift, 1,000 steps")
    axes[1, 0].set_ylabel("Decoded CoM drift, 1,000 steps")
    fig.suptitle("N-body conservation and short-horizon accuracy", x=0.02, ha="left")
    fig.savefig(directory / "kc_nbody_pareto.png", dpi=240)
    plt.close(fig)


def plot_controls(directory: Path) -> None:
    rows = {(r["variant"], r["arm_key"]): r for r in read_csv(directory / "kc_nbody_controls.csv")}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), layout="constrained")
    panels = (
        ("Velocity supervision", "p1_vel_mse", ("primary", "supervise_vel"), ("Position only", "Pos. + vel.")),
        ("Batch-size intervention", "p1_pos_mse", ("primary", "batch_32"), ("Batch 100", "Batch 32")),
        ("Rollout precision", "linmom_drift", ("all_fp32", "primary", "all_fp64"),
         ("FP32", "Upstream", "End-to-end FP64")),
    )
    for axis, (title, metric, variants, labels) in zip(axes, panels):
        for arm, label, color in zip(ARMS, LABELS, COLORS):
            values = [positive(rows[variant, arm], metric) for variant in variants]
            axis.plot(range(len(values)), values, marker="o", linewidth=1.5, color=color, label=label)
        axis.set(title=title, yscale="log", xticks=range(len(labels)), xticklabels=labels)
        axis.tick_params(axis="x", labelsize=8)
    for axis, label in zip(axes, ("Velocity MSE", "Position MSE", "Linear momentum drift")):
        axis.set_ylabel(label)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6, frameon=False)
    fig.suptitle("Charged system, seed 42", x=0.02, ha="left")
    fig.savefig(directory / "kc_nbody_controls.png", dpi=240)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-dir", type=Path, default=Path("figures"))
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e2e6eb", "grid.linewidth": 0.6,
    })
    plot_primary(args.figures_dir)
    plot_controls(args.figures_dir)


if __name__ == "__main__":
    main()
