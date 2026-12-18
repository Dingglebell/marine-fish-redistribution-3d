"""Generate publication-ready IEEE figures for V1a (FISHGLOB) & V1b (Simulation).

Standardized with Lato sans-serif (TrueType embedded PDF + 300 DPI PNG) and the
shared colorblind- and grayscale-safe Editorial Hierarchy palette:
  M0: #94A3B8 | M1: #3B82A6 | M2: #0F6B5E
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_COLORS = {"M0": "#94A3B8", "M1": "#3B82A6", "M2": "#0F6B5E"}
ZERO_LABEL_COLORS = {"M0": "#64748B", "M1": "#3B82A6", "M2": "#0F6B5E"}
METHOD_LABELS = {
    "M0": "M0 (Uncorrected)",
    "M1": "M1 (Grid–Year Balanced)",
    "M2": "M2 (Target-Group Weighted)",
}


def register_preferred_fonts() -> None:
    """Register system Lato TTF fonts if available (graceful fallback on other OSes)."""
    lato_dir = Path("/usr/share/fonts/truetype/lato")
    if lato_dir.is_dir():
        for name in ("Lato-Regular.ttf", "Lato-Bold.ttf", "Lato-Italic.ttf", "Lato-BoldItalic.ttf"):
            fp = lato_dir / name
            if fp.is_file():
                fm.fontManager.addfont(str(fp))


def setup_ieee_style() -> None:
    register_preferred_fonts()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Lato", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Lato",
            "mathtext.it": "Lato:italic",
            "mathtext.bf": "Lato:bold",
            "mathtext.cal": "Lato:italic",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 10.5,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.2,
            "legend.fontsize": 10.0,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "text.color": "#1a1a1a",
            "axes.labelcolor": "#1a1a1a",
            "xtick.color": "#2b2b2b",
            "ytick.color": "#2b2b2b",
            "axes.edgecolor": "#595959",
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.color": "#94a3b8",
            "figure.dpi": 300,
        }
    )


def save_fig_all(fig: plt.Figure, out_png: Path, paper_dir: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)
    paper_png = paper_dir / out_png.name
    paper_pdf = paper_dir / out_png.with_suffix(".pdf").name
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(paper_png, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(paper_pdf, bbox_inches="tight", pad_inches=0.06, facecolor="white")


def plot_v1a_fishglob(summary_csv: Path, out_png: Path, paper_dir: Path) -> None:
    df = pd.read_csv(summary_csv)
    scenarios = ["lat_time_bias", "depth_time_bias", "combined_bias"]
    scenario_labels = ["Lat-Time", "Depth-Time", "Combined"]
    methods = ["M0", "M1", "M2"]

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.3))
    metrics_cfg = [
        ("latitude_deg", "rmse_ols", "(a) Lat. RMSE (°/dec)", axes[0, 0]),
        ("depth_m", "rmse_ols", "(b) Depth RMSE (m/dec)", axes[0, 1]),
        ("latitude_deg", "sign_error_rate_ols", "(c) Lat. Sign Error Rate", axes[1, 0]),
        ("latitude_deg", "ci95_coverage", "(d) Lat. 95% CI Coverage", axes[1, 1]),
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
            bars = ax.bar(
                x + (i - 1) * width,
                vals,
                width=width,
                color=METHOD_COLORS[m],
                label=METHOD_LABELS[m],
                edgecolor="#2b2b2b",
                linewidth=0.5,
            )
            if "coverage" in col:
                for b, v in zip(bars, vals):
                    if v == 0.0:
                        ax.text(
                            b.get_x() + b.get_width() / 2,
                            0.02,
                            "0",
                            ha="center",
                            va="bottom",
                            fontsize=8.5,
                            fontweight="bold",
                            color=ZERO_LABEL_COLORS[m],
                        )
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_labels)
        ax.set_title(title, pad=4, fontweight="bold")
        if "coverage" in col:
            ax.axhline(0.95, color="#1a1a1a", linestyle="--", linewidth=1.0)
            ax.text(2.42, 0.97, "95%", ha="right", va="bottom", fontsize=9.0, color="#1a1a1a")
            ax.set_ylim(0, 1.12)
        elif "error_rate" in col:
            ax.set_ylim(0, 0.60)

    handles, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        ["M0 (Uncorr.)", "M1 (Grid–Yr)", "M2 (Effort)"],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.96),
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.suptitle("V1(a): FISHGLOB Controlled Degradation", y=1.01, fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.9, w_pad=0.8)
    save_fig_all(fig, out_png, paper_dir)
    plt.close(fig)


def plot_v1b_simulation(summary_csv: Path, out_png: Path, paper_dir: Path) -> None:
    df = pd.read_csv(summary_csv)
    regimes = ["null_zero", "poleward_deep", "equator_shoal"]
    regime_labels = ["Null (0)", "Pole+Deep", "Eq+Shoal"]
    methods = ["M0", "M1", "M2"]

    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.3))
    panels = [
        ("strong_bias", "latitude_deg", "bias", "(a) Lat. Bias (°/dec)", axes[0, 0]),
        ("strong_bias", "latitude_deg", "rmse", "(b) Lat. RMSE (°/dec)", axes[0, 1]),
        ("strong_bias", "depth_m", "rmse", "(c) Depth RMSE (m/dec)", axes[1, 0]),
        ("strong_bias", "latitude_deg", "ci95_coverage", "(d) Lat. 95% CI Coverage", axes[1, 1]),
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
            bars = ax.bar(
                x + (i - 1) * width,
                vals,
                width=width,
                color=METHOD_COLORS[m],
                label=METHOD_LABELS[m],
                edgecolor="#2b2b2b",
                linewidth=0.5,
            )
            if col == "ci95_coverage":
                for b, v in zip(bars, vals):
                    if v == 0.0:
                        ax.text(
                            b.get_x() + b.get_width() / 2,
                            0.02,
                            "0",
                            ha="center",
                            va="bottom",
                            fontsize=8.5,
                            fontweight="bold",
                            color=ZERO_LABEL_COLORS[m],
                        )
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.set_title(title, pad=4, fontweight="bold")
        if col == "bias":
            ax.axhline(0.0, color="#1a1a1a", linewidth=0.8)
        elif col == "ci95_coverage":
            ax.axhline(0.95, color="#1a1a1a", linestyle="--", linewidth=1.0)
            ax.text(2.42, 0.97, "95%", ha="right", va="bottom", fontsize=9.0, color="#1a1a1a")
            ax.set_ylim(0, 1.12)

    handles, _ = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        ["M0 (Uncorr.)", "M1 (Grid–Yr)", "M2 (Effort)"],
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.96),
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.suptitle("V1(b): Known-Trend Simulation (Strong Bias)", y=1.01, fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.9, w_pad=0.8)
    save_fig_all(fig, out_png, paper_dir)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate V1a and V1b publication figures.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()

    setup_ieee_style()
    out_dir = args.repo_root / "data/outputs"
    fig_dir = out_dir / "figures"
    paper_dir = args.repo_root / "paper/figures"

    v1a_csv = out_dir / "v1a_fishglob_summary.csv"
    v1b_csv = out_dir / "v1b_simulation_summary.csv"
    if v1a_csv.exists():
        plot_v1a_fishglob(v1a_csv, fig_dir / "fig_v1a_fishglob_validation.png", paper_dir)
        print(f"Saved {fig_dir / 'fig_v1a_fishglob_validation.png'} (+ paper PNG/PDF)")
    if v1b_csv.exists():
        plot_v1b_simulation(v1b_csv, fig_dir / "fig_v1b_simulation_validation.png", paper_dir)
        print(f"Saved {fig_dir / 'fig_v1b_simulation_validation.png'} (+ paper PNG/PDF)")


if __name__ == "__main__":
    main()
