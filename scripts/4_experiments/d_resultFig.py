"""Generate publication-ready IEEE figures for E1, E2, E3, and B1 (vector PDF + 300 DPI PNG).

Standardized with Lato sans-serif (TrueType embedded PDF + 300 DPI PNG) and the
shared colorblind- and grayscale-safe Editorial Hierarchy palette:
  M0: #94A3B8 | M1: #3B82A6 | M2: #0F6B5E
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/outputs"
FIG = OUT / "figures"
PAPER_FIG = ROOT / "paper/figures"
FIG.mkdir(parents=True, exist_ok=True)
PAPER_FIG.mkdir(parents=True, exist_ok=True)

# Shared colorblind- & grayscale-safe Editorial Hierarchy palette
COLORS = {"M0": "#94A3B8", "M1": "#3B82A6", "M2": "#0F6B5E"}

# Harmonized secondary editorial accents (colorblind-safe warm/neutral complements)
C_AMBER = "#C97A2B"       # Warm muted amber
C_TERRA = "#C05621"       # Burnt terracotta (overshoot / speedup / richness highlight)
C_SLATE_DARK = "#475569"  # Dark editorial slate
C_SLATE_MID = "#64748B"   # Medium slate
C_SLATE_LIGHT = "#CBD5E1" # Light slate
C_INK = "#1a1a1a"
C_CHARCOAL = "#2b2b2b"


def register_preferred_fonts() -> None:
    """Register system Lato TTF fonts if available (graceful fallback on other OSes)."""
    lato_dir = Path("/usr/share/fonts/truetype/lato")
    if lato_dir.is_dir():
        for name in ("Lato-Regular.ttf", "Lato-Bold.ttf", "Lato-Italic.ttf", "Lato-BoldItalic.ttf"):
            fp = lato_dir / name
            if fp.is_file():
                fm.fontManager.addfont(str(fp))


register_preferred_fonts()

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Lato", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Lato",
    "mathtext.it": "Lato:italic",
    "mathtext.bf": "Lato:bold",
    "mathtext.cal": "Lato:italic",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.4,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "text.color": C_INK,
    "axes.labelcolor": C_INK,
    "xtick.color": C_CHARCOAL,
    "ytick.color": C_CHARCOAL,
    "axes.edgecolor": "#595959",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.color": "#94a3b8",
    "figure.dpi": 300,
})


def save_fig_all(fig: plt.Figure, filename: str, pad: float = 0.05) -> None:
    out_png = FIG / filename
    paper_png = PAPER_FIG / filename
    paper_pdf = PAPER_FIG / Path(filename).with_suffix(".pdf").name
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=pad, facecolor="white")
    fig.savefig(paper_png, dpi=300, bbox_inches="tight", pad_inches=pad, facecolor="white")
    fig.savefig(paper_pdf, bbox_inches="tight", pad_inches=pad, facecolor="white")
    print(f"Saved: {out_png} (+ {paper_pdf.name})")


# === FIG. 4 (E1 / RQ2): GLOBAL 3D REDISTRIBUTION M0 vs M1 vs M2 ===
e1 = pd.read_csv(OUT / "e1_global_summary.csv")
fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.75))
m_labels = ["M0", "M1", "M2"]
m_colors = [COLORS["M0"], COLORS["M1"], COLORS["M2"]]

# (a) Latitude (km/decade)
ax = axes[0]
sub = e1[(e1["dimension"] == "Latitude") & (e1["method_key"].isin(["m0", "m1", "m2"]))]
y = sub["median_ols"].to_numpy()
yerr = [y - sub["ols_ci95_low"].to_numpy(), sub["ols_ci95_high"].to_numpy() - y]
ax.bar(m_labels, y, yerr=yerr, capsize=3.5, color=m_colors, edgecolor=C_CHARCOAL, linewidth=0.65, alpha=0.95)
ax.axhline(0, color=C_INK, linewidth=0.8)
for i, val in enumerate(y):
    ax.text(i + 0.11, val + 0.35, f"{val:+.2f}", fontsize=7.9, fontweight="bold", color=C_INK)
ax.set_ylabel("Poleward shift (km/dec)")
ax.set_title("(a) Latitude (n=4,359)", fontweight="bold")
ax.set_xlim(-0.55, 2.70)
ax.set_ylim(-5.2, 11.4)

# (b) Depth: Median (primary) vs Mean (sensitivity)
ax = axes[1]
d_med = e1[(e1["dimension"] == "Depth (Median)") & (e1["method_key"].isin(["m0_med", "m1_med", "m2_med"]))]
d_mean = e1[(e1["dimension"] == "Depth (Mean sensitivity)") & (e1["method_key"].isin(["m0_mean", "m1_mean", "m2_mean"]))]
x = np.arange(3)
w = 0.36
y1 = d_med["median_ols"].to_numpy()
e1_err = [y1 - d_med["ols_ci95_low"].to_numpy(), d_med["ols_ci95_high"].to_numpy() - y1]
y2 = d_mean["median_ols"].to_numpy()
e2_err = [y2 - d_mean["ols_ci95_low"].to_numpy(), d_mean["ols_ci95_high"].to_numpy() - y2]
ax.bar(x - w/2, y1, width=w, yerr=e1_err, capsize=2.8, color=m_colors, edgecolor=C_CHARCOAL, linewidth=0.65, label="Median")
ax.bar(x + w/2, y2, width=w, yerr=e2_err, capsize=2.8, color=m_colors, edgecolor=C_CHARCOAL, linewidth=0.65, alpha=0.45, hatch="///", label="Mean (sens.)")
for i in range(3):
    lbl1 = "0.00" if abs(y1[i]) < 0.005 else f"{y1[i]:+.2f}"
    ax.text(x[i] - w*0.60, d_med["ols_ci95_high"].iloc[i] + 0.022, lbl1, ha="center", fontsize=7.4, fontweight="bold", color=C_INK)
    ax.text(x[i] + w*0.62, d_mean["ols_ci95_high"].iloc[i] + 0.022, f"{y2[i]:+.2f}", ha="center", fontsize=7.2, color=C_CHARCOAL)
ax.axhline(0, color=C_INK, linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(m_labels)
ax.set_ylabel("Deepening (m/dec)")
ax.set_title("(b) Depth (n=2,273)", fontweight="bold")
ax.set_ylim(-0.28, 0.68)
ax.legend(frameon=True, loc="upper right", fontsize=7.6, framealpha=0.92, handlelength=1.4)

# (c) Realized Thermal Niche (°C/decade)
ax = axes[2]
sub = e1[(e1["dimension"] == "Thermal Niche") & (e1["method_key"].isin(["m0", "m1", "m2"]))]
y = sub["median_ols"].to_numpy()
yerr = [y - sub["ols_ci95_low"].to_numpy(), sub["ols_ci95_high"].to_numpy() - y]
ax.bar(m_labels, y, yerr=yerr, capsize=3.5, color=m_colors, edgecolor=C_CHARCOAL, linewidth=0.65, alpha=0.95)
ax.axhline(0, color=C_INK, linewidth=0.8)
for i, val in enumerate(y):
    ax.text(i, sub["ols_ci95_high"].iloc[i] + 0.012, f"{val:+.3f}", ha="center", fontsize=8.0, fontweight="bold", color=C_INK)
ax.set_ylabel("Thermal trend (°C/dec)")
ax.set_title("(c) Thermal Niche (n=2,003)", fontweight="bold")
ax.set_ylim(0, 0.305)

# (d) Correction Impact (M2 vs. M0)
ax = axes[3]
dims = [("Latitude", "m2", "Lat."), ("Depth (Median)", "m2_med", "Depth"), ("Thermal Niche", "m2", "Therm.")]
rev_vals, lost_vals, d_names = [], [], []
for dim_name, mk, short_name in dims:
    r = e1[(e1["dimension"] == dim_name) & (e1["method_key"] == mk)].iloc[0]
    rev_vals.append(r["pct_sign_reversal_ols"])
    lost_vals.append(r["pct_lost_sig_fdr_of_m0sig"])
    d_names.append(short_name)
x = np.arange(len(d_names))
w = 0.36
b1 = ax.bar(x - w/2, rev_vals, width=w, color=C_AMBER, edgecolor=C_CHARCOAL, linewidth=0.65, label="Sign rev. (M0→M2)")
b2 = ax.bar(x + w/2, lost_vals, width=w, color=C_SLATE_DARK, edgecolor=C_CHARCOAL, linewidth=0.65, label="Lost BH-FDR sig.")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.9, f"{h:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=C_INK)
ax.set_xticks(x)
ax.set_xticklabels(d_names)
ax.set_ylabel("Series share (%)")
ax.set_title("(d) Correction Impact (M2 vs. M0)", fontweight="bold")
ax.set_ylim(0, 42)
ax.legend(frameon=True, loc="upper right", fontsize=7.4, framealpha=0.92, handlelength=1.3)

fig.tight_layout(w_pad=1.0)
save_fig_all(fig, "fig_e1_multidimensional_trends.png", pad=0.05)
plt.close(fig)


# === FIG. 5 (E2 / RQ3): OBSERVED vs FIXED-BASELINE WARMING & THERMAL BUFFERING ===
e2 = pd.read_csv(OUT / "e2_rq3_summary.csv")
e2_m2 = e2[e2["method_key"] == "m2"].copy()

order = [
    ("Global", "All Marine Fishes", "Global (n=2,003)"),
    ("Hemisphere", "NH", "Northern Hem. (n=1,189)"),
    ("Hemisphere", "SH", "Southern Hem. (n=814)"),
    ("Latitudinal Zone", "Polar", "Polar (n=51)"),
    ("Latitudinal Zone", "Temperate", "Temperate (n=1,004)"),
    ("Latitudinal Zone", "Tropical", "Tropical (n=948)"),
    ("Class", "Teleostei", "Teleostei (n=1,833)"),
    ("Class", "Elasmobranchii", "Elasmobranchii (n=154)"),
]
rows = []
for gt, gv, lbl in order:
    r = e2_m2[(e2_m2["group_type"] == gt) & (e2_m2["group_value"] == gv)].iloc[0].to_dict()
    r["label"] = lbl
    rows.append(r)
p = pd.DataFrame(rows)
y_pos = np.arange(len(p))[::-1]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.35), sharey=True)

# (a) Observed M2 vs Fixed-Baseline Ocean
ax = axes[0]
h = 0.36
ax.barh(y_pos + h/2, p["median_base_matched_ols"], height=h, color=COLORS["M0"], edgecolor=C_CHARCOAL, linewidth=0.6, label="Fixed-Baseline Ocean")
ax.barh(y_pos - h/2, p["median_obs_ols"], height=h, color=COLORS["M2"], edgecolor=C_CHARCOAL, linewidth=0.6, label="Observed Species (M2)")
ax.axvline(0, color=C_INK, linewidth=0.8, zorder=2)
ax.set_yticks(y_pos)
ax.set_yticklabels(p["label"], fontsize=9.2)
ax.tick_params(axis="x", labelsize=8.8)
ax.set_ylim(-1.35, len(p) - 0.30)
ax.set_xlim(-0.11, 0.34)
ax.set_xlabel("Warming rate (°C/decade)", fontsize=9.4)
ax.set_title("(a) Observed vs. Fixed-Baseline Warming", fontsize=10.2, fontweight="bold")
ax.legend(frameon=True, loc="lower center", ncol=2, fontsize=8.1, framealpha=0.96, edgecolor="0.7")

# (b) Forest plot Delta T = Observed - Fixed Baseline (colorblind-safe teal vs burnt terracotta)
ax = axes[1]
delta = p["median_delta_ols"].to_numpy()
xerr = [delta - p["delta_ols_ci95_low"].to_numpy(), p["delta_ols_ci95_high"].to_numpy() - delta]
pt_colors = [COLORS["M2"] if d < 0 else C_TERRA for d in delta]
for i in range(len(p)):
    ax.errorbar(
        delta[i], y_pos[i], xerr=[[xerr[0][i]], [xerr[1][i]]],
        fmt="o", color=pt_colors[i], ecolor=pt_colors[i],
        capsize=3.5, markersize=5.8, linewidth=1.55,
    )
    lbl_txt = f"{delta[i]:+.3f} ({p['pct_buffered_ols'].iloc[i]:.0f}% buf.)"
    if p["group_value"].iloc[i] == "NH":
        ax.text(p["delta_ols_ci95_low"].iloc[i] - 0.018, y_pos[i], lbl_txt, va="center", ha="right", fontsize=8.5, color=C_INK)
    elif p["group_value"].iloc[i] == "Polar":
        ax.text(delta[i] + 0.02, y_pos[i] + 0.27, lbl_txt, va="bottom", ha="center", fontsize=8.5, color=C_INK)
    else:
        ax.text(p["delta_ols_ci95_high"].iloc[i] + 0.018, y_pos[i], lbl_txt, va="center", ha="left", fontsize=8.5, color=C_INK)
ax.axvline(0, color=C_INK, linestyle="--", linewidth=0.9)
ax.tick_params(axis="x", labelsize=8.8)
ax.set_xlabel("ΔT = Observed − Fixed Baseline (°C/dec)  [← Buffering]", fontsize=9.3)
ax.set_title("(b) Thermal Buffering Effect (M2, 95% CI)", fontsize=10.2, fontweight="bold")
ax.set_xlim(-0.62, 0.56)

fig.tight_layout(w_pad=1.0)
save_fig_all(fig, "fig_e2_rq3_thermal_buffering.png", pad=0.05)
plt.close(fig)


# === FIG. 6 (E3 / RQ4): COVERAGE GAPS, 3D JOIN AUDIT & 9 SENSITIVITY VARIANTS ===
reg = pd.read_csv(OUT / "e3_rq4_coverage_by_region.csv")
yr = pd.read_csv(OUT / "e3_rq4_coverage_by_year.csv")
grep_a = pd.read_csv(OUT / "e3_rq4_grep_match_audit.csv").iloc[0]
sens = pd.read_csv(OUT / "e3_sensitivity_summary.csv")

fig, axes = plt.subplots(2, 2, figsize=(10.8, 4.95))

# (a) Spatial Sampling Inequality vs. Species Richness
ax = axes[0, 0]
x = np.arange(len(reg))
short_reg = [
    f"{r.replace('_Temperate', ' Temp.').replace('_Tropical', ' Trop.').replace('_Polar', ' Polar')}\n({v:.1f}%)"
    for r, v in zip(reg["region_band"], reg["pct_global_rows"])
]
ax.bar(x, reg["pct_global_rows"], color=COLORS["M1"], alpha=0.88, edgecolor=C_CHARCOAL, linewidth=0.6, label="Record share (%)")
ax.set_xticks(x)
ax.set_xticklabels(short_reg, fontsize=8.1)
ax.set_ylabel("Global records (%)", color=COLORS["M1"])
ax.set_ylim(0, 86)
ax2 = ax.twinx()
ax2.scatter(x, reg["n_species_total"], color=C_TERRA, marker="D", s=46, edgecolor="white", linewidth=0.65, zorder=5, label="Total species")
for xi, sp_n in zip(x, reg["n_species_total"]):
    offset = 320 if sp_n < 7000 else -580
    ax2.text(
        xi, sp_n + offset, f"{int(sp_n):,}",
        ha="center", va="bottom" if offset > 0 else "top",
        fontsize=7.4, color="#9A3412", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.82),
    )
ax2.set_ylabel("Total fish species", color=C_TERRA)
ax2.set_ylim(0, 8400)
ax2.grid(False)
ax.set_title("(a) Spatial Sampling Inequality vs. Species Richness", fontweight="bold")

# (b) Temporal Growth of OBIS Fish Records
ax = axes[0, 1]
ax.bar(yr["year"], yr["n_rows"] / 1e6, color=COLORS["M2"], alpha=0.78, edgecolor=C_CHARCOAL, linewidth=0.4)
ax.set_ylabel("Records (M / yr)", color=COLORS["M2"])
ax.set_xlabel("Year")
ax2 = ax.twinx()
ax2.plot(yr["year"], yr["n_datasets"], color=C_SLATE_DARK, linewidth=1.6, marker="o", markersize=3.2, markerfacecolor="white", markeredgewidth=1.0)
ax2.set_ylabel("Active OBIS datasets", color=C_SLATE_DARK)
ax2.grid(False)
ax.set_title("(b) Temporal Growth of OBIS Fish Records", fontweight="bold")

# (c) OBIS-GREP 3D Match Audit
ax = axes[1, 0]
cats = ["Matched 3D\n(GREP)", "GREP Coastal\nLand Cell", "Below Model\nSeafloor", "Depth\n> 2,000 m"]
vals = [grep_a["pct_matched"], grep_a["pct_grep_land_cell"], grep_a["pct_below_seafloor"], grep_a["pct_gt_2000m"]]
c_cols = [COLORS["M2"], C_AMBER, C_SLATE_MID, C_SLATE_LIGHT]
y_c = np.arange(len(cats))[::-1]
ax.barh(y_c, vals, color=c_cols, edgecolor=C_CHARCOAL, linewidth=0.65)
ax.set_yticks(y_c)
ax.set_yticklabels(cats, fontsize=8.4)
for i, v in enumerate(vals):
    x_pos = max(v, 0.8) + 1.3
    ax.text(x_pos, y_c[i], f"{v:.2f}%", va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_INK)
ax.set_xlim(0, 74)
ax.set_xlabel("Share of 3D-eligible records (%)")
ax.set_title("(c) OBIS–GREP 3D Match Audit (0% Unexplained)", fontweight="bold")

# (d) Sensitivity Analysis (M0 vs M1 vs M2 — shared Editorial Hierarchy palette)
ax = axes[1, 1]
nice_names = {
    "baseline_0.25deg": "Baseline (0.25°)",
    "m2_weight_cap_0.5": "M2 Cap = 0.5",
    "grid_1.0deg": "Grid 1.0°",
    "exclude_brackish": "Exclude Brackish",
    "dedup_cdd": "Deduplicate CDD",
    "event_level_dedup": "Event-Level Dedup",
    "lodo_drop_top1_17.94pct": "Drop Top-1 DS (17.9%)",
    "lodo_drop_top2_7.13pct": "Drop Top-2 DS (7.1%)",
    "lodo_drop_top3_6.09pct": "Drop Top-3 DS (6.1%)",
}
y_s = np.arange(len(sens))[::-1]
for i in range(len(sens)):
    ax.plot([sens["med_m0_km"].iloc[i], sens["med_m2_km"].iloc[i]], [y_s[i], y_s[i]], color="#cbd5e1", linewidth=1.4, zorder=1)
ax.scatter(sens["med_m0_km"], y_s, color=COLORS["M0"], edgecolor="#475569", linewidth=0.6, s=42, zorder=3, label="M0")
ax.scatter(sens["med_m1_km"], y_s, color=COLORS["M1"], edgecolor="#1e3a5f", linewidth=0.5, s=42, marker="s", zorder=3, label="M1")
ax.scatter(sens["med_m2_km"], y_s, color=COLORS["M2"], edgecolor="#064e3b", linewidth=0.5, s=48, marker="^", zorder=3, label="M2")
ax.axvline(0, color=C_INK, linestyle="--", linewidth=0.8)
ax.set_yticks(y_s)
ax.set_yticklabels([nice_names.get(v, v) for v in sens["variant"]], fontsize=8.2)
ax.set_xlabel("Global median latitude shift (km/decade)")
ax.set_title("(d) Sensitivity Analysis (M2 > M1 > M0 in 9/9)", fontweight="bold")
ax.legend(frameon=True, loc="upper left", fontsize=8.0, framealpha=0.92)

fig.tight_layout(h_pad=1.0, w_pad=1.1)
save_fig_all(fig, "fig_e3_rq4_coverage_sensitivity.png", pad=0.06)
plt.close(fig)


# === FIG. 7 (B1 / RQ5): APACHE SPARK SCALABILITY & CROSS-ENGINE VERIFICATION ===
sc = pd.read_csv(OUT / "b1_spark_scaling.csv")
ds = pd.read_csv(OUT / "b1_data_scaling.csv")
tc = pd.read_csv(OUT / "b1_tool_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(11.4, 2.85))

# (a) Core Scaling (1/2/4/8 threads)
ax = axes[0]
x = np.arange(len(sc))
w = 0.35
ax.bar(x - w/2, sc["cold_sec"], width=w, color=COLORS["M0"], edgecolor=C_CHARCOAL, linewidth=0.6, label="Cold (s)")
ax.bar(x + w/2, sc["warm_sec"], width=w, color=COLORS["M1"], edgecolor=C_CHARCOAL, linewidth=0.6, label="Warm (s)")
ax.set_xticks(x)
ax.set_xticklabels([f"{c} core{'s' if c > 1 else ''}" for c in sc["cores"]])
ax.set_ylabel("Runtime (s)")
ax2 = ax.twinx()
ax2.plot(x, sc["speedup_warm"], color=C_TERRA, marker="o", linewidth=1.7, label="Warm Speedup")
ax2.set_ylabel("Warm speedup (× vs. 1 core)", color=C_TERRA)
ax2.set_ylim(0, 4.45)
ax2.grid(False)
for i, sp in enumerate(sc["speedup_warm"]):
    ax2.text(
        i, sp + 0.22, f"{sp:.2f}×", ha="center", color="#9A3412", fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.84),
    )
ax.set_title("(a) Core Scaling (43.8M rows)", fontweight="bold")
ax.legend(frameon=True, loc="upper center", ncol=2, fontsize=7.8)

# (b) Data Volume Scaling & Throughput
ax = axes[1]
x = np.arange(len(ds))
slice_lbls = ["Small\n(9.2M)", "Medium\n(27.3M)", "Full\n(43.8M)"]
ax.bar(x, ds["warm_sec"], width=0.46, color=COLORS["M1"], alpha=0.88, edgecolor=C_CHARCOAL, linewidth=0.6, label="Warm Time (s)")
ax.set_xticks(x)
ax.set_xticklabels(slice_lbls)
ax.set_ylabel("Warm runtime (s)", color=COLORS["M1"])
ax.set_ylim(0, float(ds["warm_sec"].max()) * 1.30)
ax2 = ax.twinx()
tp_vals = ds["throughput_rows_per_sec_warm"] / 1e6
ax2.plot(x, tp_vals, color=COLORS["M2"], marker="s", linewidth=1.8, label="Throughput")
ax2.set_ylabel("Throughput (M rows/s)", color=COLORS["M2"])
ax2.set_ylim(0, float(tp_vals.max()) * 1.44)
ax2.grid(False)
for i, tp in enumerate(tp_vals):
    ax2.text(
        i, tp + float(tp_vals.max()) * 0.07, f"{tp:.1f}M/s", ha="center", color=COLORS["M2"], fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
    )
ax.set_title("(b) Data Volume Scaling (local[4])", fontweight="bold")

# (c) Cross-Tool Check (2022-2023, 3.7M rows)
ax = axes[2]
x = np.arange(len(tc))
t_lbls = ["Spark\n(local[4])", "DuckDB\n(4 thr.)", "pandas\n(1 proc.)"]
w = 0.28
gap = 0.06
b1 = ax.bar(x - (w/2 + gap/2), tc["cold_sec"], width=w, color=C_AMBER, edgecolor=C_CHARCOAL, linewidth=0.6, label="Cold Time (s)")
ax.set_ylabel("Cold runtime (s)", color="#9A5312")
ax.tick_params(axis="y", labelcolor="#9A5312")
ax.set_ylim(0, float(tc["cold_sec"].max()) * 1.38)
for bar in b1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.16, f"{h:.2f}s", ha="center", fontsize=7.6, color="#9A5312", fontweight="bold")

ax2 = ax.twinx()
b2 = ax2.bar(x + (w/2 + gap/2), tc["peak_ram_gb"], width=w, color=C_SLATE_DARK, edgecolor=C_CHARCOAL, linewidth=0.6, label="Peak RAM (GiB)")
ax2.set_ylabel("Peak RAM (GiB)", color=C_SLATE_DARK)
ax2.tick_params(axis="y", labelcolor=C_SLATE_DARK)
ax2.set_ylim(0, 4.55)
ax2.grid(False)
for i, bar in enumerate(b2):
    h = bar.get_height()
    if i == 0:
        x_txt, ha_mode = bar.get_x() + 0.06, "left"
    elif i == 1:
        x_txt, ha_mode = bar.get_x() + 0.03, "left"
    else:
        x_txt, ha_mode = bar.get_x() + bar.get_width()/2, "center"
    ax2.text(x_txt, h + 0.14, f"{h:.2f} GiB", ha=ha_mode, fontsize=7.4, color=C_SLATE_DARK, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(t_lbls)
ax.set_title("(c) Cross-Tool Check (3.7M rows)", fontweight="bold")
max_d = max(float(tc["max_abs_diff_lat_m0"].max()), float(tc["max_abs_diff_lat_m1"].max()), float(tc["max_abs_diff_lat_m2"].max()))
n_m = int(tc["matched_rows_vs_spark"].iloc[0])
ax.text(
    0.69, 0.54, f"{n_m:,}/{n_m:,} rows matched\nmax |diff| ≤ {max_d:.2e}",
    transform=ax.transAxes, ha="center", va="center", fontsize=7.3, color=C_INK,
    bbox=dict(boxstyle="round,pad=0.26", facecolor="#f8fafc", edgecolor="#94a3b8"),
)
handles = [b1, b2]
labels = ["Cold Time (s)", "Peak RAM (GiB)"]
ax.legend(handles, labels, frameon=True, loc="upper right", fontsize=7.6)

fig.tight_layout(w_pad=1.0)
save_fig_all(fig, "fig_b1_spark_benchmark.png", pad=0.05)
plt.close(fig)
