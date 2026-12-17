"""Generate publication-ready IEEE figures for V1a (FISHGLOB) & V1b (Simulation)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_COLORS = {"M0": "#d62728", "M1": "#1f77b4", "M2": "#2ca02c"}
METHOD_LABELS = {
    "M0": "M0 (Uncorrected)",
    "M1": "M1 (Grid-Year Balanced)",
    "M2": "M2 (Effort-Weighted)",
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 300,
        }
    )


def plot_v1a_fishglob(summary_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(summary_csv)
    scenarios = ["lat_time_bias", "depth_time_bias", "combined_bias"]
    scenario_labels = ["Lat-Time Bias", "Depth-Time Bias", "Combined Bias"]
    methods = ["M0", "M1", "M2"]

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
    metrics_cfg = [
        ("latitude_deg", "rmse_ols", "(a) Latitude RMSE (°/decade)", axes[0, 0]),
        ("depth_m", "rmse_ols", "(b) Depth RMSE (m/decade)", axes[0, 1]),
        ("latitude_deg", "sign_error_rate_ols", "(c) Latitude Sign Error Rate", axes[1, 0]),
        ("latitude_deg", "ci95_coverage", "(d) Latitude 95% CI Coverage", axes[1, 1]),
    ]

    x = np.arange(len(scenarios))
    width = 0.25

    for metric_name, col, title, ax in metrics_cfg:
        sub = df.loc[df["metric"] == metric_name]
        for i, m in enumerate(methods):
            vals = []
            for sc in scenarios:
                row = sub.loc[(sub["scenario"] == sc) & (sub["method"] == m), col]
                vals.append(float(row.iloc[0]) if len(row) else np.nan)
            ax.bar(
                x + (i - 1) * width,
                vals,
                width=width,
                color=METHOD_COLORS[m],
                label=METHOD_LABELS[m],
                edgecolor="black",
                linewidth=0.4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_labels)
        ax.set_title(title)
        if "coverage" in col:
            ax.axhline(0.95, color="black", linestyle="--", linewidth=0.9)
            ax.text(2.42, 0.965, "Nominal 95%", ha="right", va="bottom", fontsize=7.5)
            ax.set_ylim(0, 1.08)
        elif "error_rate" in col:
            ax.set_ylim(0, max(0.55, ax.get_ylim()[1] * 1.1))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("V1(a): FISHGLOB v2.0.1 Controlled Sampling Degradation (M0 vs. M1 vs. M2)", y=1.03, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_v1b_simulation(summary_csv: Path, out_png: Path) -> None:
    df = pd.read_csv(summary_csv)
    regimes = ["null_zero", "poleward_deep", "equator_shoal"]
    regime_labels = ["Null (0)", "Poleward + Deep", "Equator + Shoal"]
    methods = ["M0", "M1", "M2"]

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2))
    panels = [
        ("strong_bias", "latitude_deg", "bias", "(a) Strong Bias: Latitude Bias (°/decade)", axes[0, 0]),
        ("strong_bias", "latitude_deg", "rmse", "(b) Strong Bias: Latitude RMSE (°/decade)", axes[0, 1]),
        ("strong_bias", "depth_m", "rmse", "(c) Strong Bias: Depth RMSE (m/decade)", axes[1, 0]),
        ("strong_bias", "latitude_deg", "ci95_coverage", "(d) Strong Bias: Latitude 95% CI Coverage", axes[1, 1]),
    ]

    x = np.arange(len(regimes))
    width = 0.25

    for bias_name, metric_name, col, title, ax in panels:
        sub = df.loc[(df["bias_regime"] == bias_name) & (df["metric"] == metric_name)]
        for i, m in enumerate(methods):
            vals = []
            for rg in regimes:
                row = sub.loc[(sub["trend_regime"] == rg) & (sub["method"] == m), col]
                vals.append(float(row.iloc[0]) if len(row) else np.nan)
            ax.bar(
                x + (i - 1) * width,
                vals,
                width=width,
                color=METHOD_COLORS[m],
                label=METHOD_LABELS[m],
                edgecolor="black",
                linewidth=0.4,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.set_title(title)
        if col == "bias":
            ax.axhline(0.0, color="black", linewidth=0.8)
        elif col == "ci95_coverage":
            ax.axhline(0.95, color="black", linestyle="--", linewidth=0.9)
            ax.text(2.42, 0.965, "Nominal 95%", ha="right", va="bottom", fontsize=7.5)
            ax.set_ylim(0, 1.08)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle("V1(b): Known-Trend Simulation under Strong Spatio-Temporal Bias", y=1.03, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate V1a and V1b publication figures.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()

    setup_ieee_style()
    out_dir = args.repo_root / "data/outputs"
    fig_dir = out_dir / "figures"

    v1a_csv = out_dir / "v1a_fishglob_summary.csv"
    v1b_csv = out_dir / "v1b_simulation_summary.csv"
    if v1a_csv.exists():
        plot_v1a_fishglob(v1a_csv, fig_dir / "fig_v1a_fishglob_validation.png")
        print(f"Saved {fig_dir / 'fig_v1a_fishglob_validation.png'}")
    if v1b_csv.exists():
        plot_v1b_simulation(v1b_csv, fig_dir / "fig_v1b_simulation_validation.png")
        print(f"Saved {fig_dir / 'fig_v1b_simulation_validation.png'}")


if __name__ == "__main__":
    main()
