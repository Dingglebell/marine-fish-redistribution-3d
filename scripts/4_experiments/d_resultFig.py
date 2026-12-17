"""Xuat 4 bieu do IEEE 300 DPI cho E1, E2, E3 va B1."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "data/outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {"M0": "#d62728", "M1": "#1f77b4", "M2": "#2ca02c"}

plt.rcParams.update({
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
})
print("San sang ve 4 hinh IEEE 300 DPI vao:", FIG)


# === HINH 1 (E1 / RQ2): XU HUONG DA CHIEU M0 vs M1 vs M2 & TAC DONG HIEU CHINH ===
e1 = pd.read_csv(OUT / "e1_global_summary.csv")
fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.6))
m_labels = ["M0", "M1", "M2"]
m_colors = [COLORS["M0"], COLORS["M1"], COLORS["M2"]]

# (a) Vi do (km/decade)
ax = axes[0, 0]
sub = e1[(e1["dimension"] == "Latitude") & (e1["method_key"].isin(["m0", "m1", "m2"]))]
y = sub["median_ols"].to_numpy()
yerr = [y - sub["ols_ci95_low"].to_numpy(), sub["ols_ci95_high"].to_numpy() - y]
bars = ax.bar(m_labels, y, yerr=yerr, capsize=4, color=m_colors, edgecolor="black", linewidth=0.7, alpha=0.9)
ax.axhline(0, color="black", linewidth=0.8)
for i, val in enumerate(y):
    ax.text(i + 0.14, val + 0.25, f"{val:+.2f}", fontsize=8, fontweight="bold")
ax.set_ylabel("Poleward shift (km/decade)")
ax.set_title("(a) Latitude Shift (n = 4,359 series)")
ax.set_ylim(-5.5, 11.5)

# (b) Do sau: Trung vi (chinh) vs Trung binh (do nhay)
ax = axes[0, 1]
d_med = e1[(e1["dimension"] == "Depth (Median)") & (e1["method_key"].isin(["m0_med", "m1_med", "m2_med"]))]
d_mean = e1[(e1["dimension"] == "Depth (Mean sensitivity)") & (e1["method_key"].isin(["m0_mean", "m1_mean", "m2_mean"]))]
x = np.arange(3)
w = 0.34
y1 = d_med["median_ols"].to_numpy()
e1_err = [y1 - d_med["ols_ci95_low"].to_numpy(), d_med["ols_ci95_high"].to_numpy() - y1]
y2 = d_mean["median_ols"].to_numpy()
e2_err = [y2 - d_mean["ols_ci95_low"].to_numpy(), d_mean["ols_ci95_high"].to_numpy() - y2]
ax.bar(x - w/2, y1, width=w, yerr=e1_err, capsize=3, color=m_colors, edgecolor="black", linewidth=0.7, label="Median (Primary)")
ax.bar(x + w/2, y2, width=w, yerr=e2_err, capsize=3, color=m_colors, edgecolor="black", linewidth=0.7, alpha=0.45, hatch="///", label="Mean (Sensitivity)")
for i in range(3):
    ax.text(x[i] - w/2, d_med["ols_ci95_high"].iloc[i] + 0.018, f"{y1[i]:+.2f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.text(x[i] + w/2, d_mean["ols_ci95_high"].iloc[i] + 0.018, f"{y2[i]:+.2f}", ha="center", fontsize=7.2)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x)
ax.set_xticklabels(m_labels)
ax.set_ylabel("Deepening rate (m/decade)")
ax.set_title("(b) Depth Shift (n = 2,273 series)")
ax.set_ylim(-0.28, 0.64)
ax.legend(frameon=True, loc="upper right")

# (c) O nhiet thuc te (degC/decade)
ax = axes[1, 0]
sub = e1[(e1["dimension"] == "Thermal Niche") & (e1["method_key"].isin(["m0", "m1", "m2"]))]
y = sub["median_ols"].to_numpy()
yerr = [y - sub["ols_ci95_low"].to_numpy(), sub["ols_ci95_high"].to_numpy() - y]
ax.bar(m_labels, y, yerr=yerr, capsize=4, color=m_colors, edgecolor="black", linewidth=0.7, alpha=0.9)
ax.axhline(0, color="black", linewidth=0.8)
for i, val in enumerate(y):
    ax.text(i, sub["ols_ci95_high"].iloc[i] + 0.012, f"{val:+.3f}", ha="center", fontsize=8, fontweight="bold")
ax.set_ylabel("Thermal exposure trend (°C/decade)")
ax.set_title("(c) Realized Thermal Niche (n = 2,003 series)")
ax.set_ylim(0, 0.30)

# (d) Tac dong cua hieu chinh M2 so voi M0 (% dao chieu & % mat y nghia FDR)
ax = axes[1, 1]
dims = [("Latitude", "m2", "Latitude"), ("Depth (Median)", "m2_med", "Depth"), ("Thermal Niche", "m2", "Thermal")]
rev_vals, lost_vals, d_names = [], [], []
for dim_name, mk, short_name in dims:
    r = e1[(e1["dimension"] == dim_name) & (e1["method_key"] == mk)].iloc[0]
    rev_vals.append(r["pct_sign_reversal_ols"])
    lost_vals.append(r["pct_lost_sig_fdr_of_m0sig"])
    d_names.append(short_name)
x = np.arange(len(d_names))
w = 0.34
b1 = ax.bar(x - w/2, rev_vals, width=w, color="#ff7f0e", edgecolor="black", linewidth=0.7, label="Sign Reversal (M0 → M2)")
b2 = ax.bar(x + w/2, lost_vals, width=w, color="#9467bd", edgecolor="black", linewidth=0.7, label="Lost BH-FDR Sig. (of M0 sig.)")
for bar in list(b1) + list(b2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.8, f"{h:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(d_names)
ax.set_ylabel("Percentage of species series (%)")
ax.set_title("(d) Impact of Bias Correction (M2 vs. M0)")
ax.set_ylim(0, 40)
ax.legend(frameon=True, loc="upper right")

fig.suptitle("E1 (RQ2): Global Multi-Dimensional Marine Fish Redistribution (1993–2024)", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.95))
out_path = FIG / "fig_e1_multidimensional_trends.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
print("Saved:", out_path)
plt.close(fig)


# === HINH 2 (E2 / RQ3): QUAN SAT vs NEN CO DINH & HIEU UNG NE NONG LEN (DELTA T) ===
e2 = pd.read_csv(OUT / "e2_rq3_summary.csv")
e2_m2 = e2[e2["method_key"] == "m2"].copy()

# Sap xep thu tu cac nhom de nhin ro doi lap Global / NH-SH / Doi vi do / Lop ca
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

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)

# (a) Quan sat M2 vs Nen co dinh
ax = axes[0]
h = 0.36
ax.barh(y_pos + h/2, p["median_base_matched_ols"], height=h, color="#7f7f7f", edgecolor="black", linewidth=0.6, label="Fixed-Baseline Ocean")
ax.barh(y_pos - h/2, p["median_obs_ols"], height=h, color=COLORS["M2"], edgecolor="black", linewidth=0.6, label="Observed Species (M2)")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(p["label"])
ax.set_ylim(-1.15, len(p) - 0.35)
ax.set_xlabel("Warming rate (°C/decade)")
ax.set_title("(a) Observed vs. Fixed-Baseline Warming")
ax.legend(frameon=True, loc="lower right", ncol=2, fontsize=7.5)

# (b) Forest plot Delta T = Observed - Fixed Baseline (dau - = NE nong len)
ax = axes[1]
delta = p["median_delta_ols"].to_numpy()
xerr = [delta - p["delta_ols_ci95_low"].to_numpy(), p["delta_ols_ci95_high"].to_numpy() - delta]
pt_colors = ["#1f77b4" if d < 0 else "#d62728" for d in delta]
for i in range(len(p)):
    ax.errorbar(delta[i], y_pos[i], xerr=[[xerr[0][i]], [xerr[1][i]]], fmt="o", color=pt_colors[i],
                ecolor=pt_colors[i], capsize=3.5, markersize=6, linewidth=1.4)
    lbl_txt = f"{delta[i]:+.3f} ({p['pct_buffered_ols'].iloc[i]:.0f}% buf.)"
    if p["group_value"].iloc[i] == "NH":
        ax.text(p["delta_ols_ci95_low"].iloc[i] - 0.015, y_pos[i], lbl_txt, va="center", ha="right", fontsize=7.5)
    elif p["group_value"].iloc[i] == "Polar":
        ax.text(delta[i], y_pos[i] + 0.27, lbl_txt, va="bottom", ha="center", fontsize=7.5)
    else:
        ax.text(p["delta_ols_ci95_high"].iloc[i] + 0.015, y_pos[i], lbl_txt, va="center", ha="left", fontsize=7.5)
ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
ax.set_xlabel("ΔT = Observed − Fixed Baseline (°C/decade)  [← Thermal Buffering]")
ax.set_title("(b) Thermal Buffering Effect (M2, 95% CI)")
ax.set_xlim(-0.46, 0.44)

fig.suptitle("E2 (RQ3): Does Redistribution Buffer Marine Fishes from Ocean Warming?", fontsize=11, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.94))
out_path = FIG / "fig_e2_rq3_thermal_buffering.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
print("Saved:", out_path)
plt.close(fig)


# === HINH 3 (E3 / RQ4): BAT BINH DANG DO PHU, GHEP GREP & 8 KICH BAN DO NHAY ===
reg = pd.read_csv(OUT / "e3_rq4_coverage_by_region.csv")
yr = pd.read_csv(OUT / "e3_rq4_coverage_by_year.csv")
grep_a = pd.read_csv(OUT / "e3_rq4_grep_match_audit.csv").iloc[0]
sens = pd.read_csv(OUT / "e3_sensitivity_summary.csv")

fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.0))

# (a) Bat binh dang khong gian: % ban ghi vs So loai
ax = axes[0, 0]
x = np.arange(len(reg))
ax.bar(x, reg["pct_global_rows"], color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.6, label="% Global Records")
ax.set_xticks(x)
ax.set_xticklabels(reg["region_band"], rotation=25, ha="right")
ax.set_ylabel("Share of global records (%)", color="#1f77b4")
ax.set_ylim(0, 88)
for i, v in enumerate(reg["pct_global_rows"]):
    y_off = 9.0 if v < 1.0 else 1.8
    ax.text(i, v + y_off, f"{v:.1f}%", ha="center", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.8) if v < 1.0 else None)
ax2 = ax.twinx()
ax2.plot(x, reg["n_species_total"], color="#d62728", marker="o", linewidth=1.6, label="Total Species")
ax2.set_ylabel("Total fish species", color="#d62728")
ax2.grid(False)
ax.set_title("(a) Spatial Sampling Inequality vs. Biodiversity")

# (b) Bung no du lieu theo thoi gian 1993-2024
ax = axes[0, 1]
ax.bar(yr["year"], yr["n_rows"] / 1e6, color="#2ca02c", alpha=0.75, edgecolor="black", linewidth=0.4)
ax.set_ylabel("Records (millions / year)", color="#2ca02c")
ax.set_xlabel("Year")
ax2 = ax.twinx()
ax2.plot(yr["year"], yr["n_datasets"], color="#1f77b4", linewidth=1.6, marker=".")
ax2.set_ylabel("Active OBIS datasets", color="#1f77b4")
ax2.grid(False)
ax.set_title("(b) Temporal Growth of OBIS Marine Fish Records")

# (c) Kiem ke ghep GREP 3D (25.23M dong)
ax = axes[1, 0]
cats = ["Matched 3D\n(GREP)", "GREP Coastal\nLand Cell", "Below Model\nSeafloor", "Depth\n> 2,000 m"]
vals = [grep_a["pct_matched"], grep_a["pct_grep_land_cell"], grep_a["pct_below_seafloor"], grep_a["pct_gt_2000m"]]
c_cols = ["#2ca02c", "#ff7f0e", "#9467bd", "#7f7f7f"]
y_c = np.arange(len(cats))[::-1]
ax.barh(y_c, vals, color=c_cols, edgecolor="black", linewidth=0.7)
ax.set_yticks(y_c)
ax.set_yticklabels(cats)
for i, v in enumerate(vals):
    x_pos = max(v, 0.8) + 1.3
    ax.text(x_pos, y_c[i], f"{v:.2f}%", va="center", ha="left", fontsize=8, fontweight="bold")
ax.set_xlim(0, 76)
ax.set_xlabel("Percentage of 3D-eligible records (%)")
ax.set_title("(c) OBIS–GREP 3D Match Audit (0% Unexplained)")

# (d) 8 kich ban kiem tra do nhay (M0 vs M1 vs M2)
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
    ax.plot([sens["med_m0_km"].iloc[i], sens["med_m2_km"].iloc[i]], [y_s[i], y_s[i]], color="gray", linewidth=1.2, zorder=1)
ax.scatter(sens["med_m0_km"], y_s, color=COLORS["M0"], s=42, zorder=3, label="M0")
ax.scatter(sens["med_m1_km"], y_s, color=COLORS["M1"], s=42, marker="s", zorder=3, label="M1")
ax.scatter(sens["med_m2_km"], y_s, color=COLORS["M2"], s=48, marker="^", zorder=3, label="M2")
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
ax.set_yticks(y_s)
ax.set_yticklabels([nice_names.get(v, v) for v in sens["variant"]])
ax.set_xlabel("Global median latitude shift (km/decade)")
ax.set_title("(d) Sensitivity Analysis (M2 > M1 > M0 in 9/9)")
ax.legend(frameon=True, loc="upper left")

fig.suptitle("E3 (RQ4): Global Data Coverage Gaps and Methodological Sensitivity", fontsize=11, fontweight="bold", y=0.985)
fig.tight_layout(rect=(0.015, 0.0, 1.0, 0.945))
out_path = FIG / "fig_e3_rq4_coverage_sensitivity.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
print("Saved:", out_path)
plt.close(fig)


# === HINH 4 (B1 / RQ5): HIEU NANG APACHE SPARK & DOI CHIEU DUCKDB / PANDAS ===
sc = pd.read_csv(OUT / "b1_spark_scaling.csv")
ds = pd.read_csv(OUT / "b1_data_scaling.csv")
tc = pd.read_csv(OUT / "b1_tool_comparison.csv")

fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.9))

# (a) Strong scaling 1/2/4/8 loi
ax = axes[0]
x = np.arange(len(sc))
w = 0.35
ax.bar(x - w/2, sc["cold_sec"], width=w, color="#1f77b4", edgecolor="black", linewidth=0.6, label="Cold (s)")
ax.bar(x + w/2, sc["warm_sec"], width=w, color="#2ca02c", edgecolor="black", linewidth=0.6, label="Warm (s)")
ax.set_xticks(x)
ax.set_xticklabels([f"{c} core{'s' if c > 1 else ''}" for c in sc["cores"]])
ax.set_ylabel("Runtime (seconds)")
ax2 = ax.twinx()
ax2.plot(x, sc["speedup_warm"], color="#d62728", marker="o", linewidth=1.7, label="Warm Speedup")
ax2.set_ylabel("Speedup (× vs. 1 core)", color="#d62728")
ax2.set_ylim(0, 4.4)
ax2.grid(False)
for i, sp in enumerate(sc["speedup_warm"]):
    ax2.text(i, sp + 0.18, f"{sp:.2f}×", ha="center", color="#d62728", fontsize=7.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82))
ax.set_title("(a) Core Scaling (43.8M rows)")
ax.legend(frameon=True, loc="upper center", ncol=2, fontsize=7.5)

# (b) Data scaling & Throughput
ax = axes[1]
x = np.arange(len(ds))
slice_lbls = ["Small\n(9.2M)", "Medium\n(27.3M)", "Full\n(43.8M)"]
ax.bar(x, ds["warm_sec"], width=0.48, color="#1f77b4", alpha=0.85, edgecolor="black", linewidth=0.6, label="Warm Time (s)")
ax.set_xticks(x)
ax.set_xticklabels(slice_lbls)
ax.set_ylabel("Warm runtime (seconds)", color="#1f77b4")
ax.set_ylim(0, float(ds["warm_sec"].max()) * 1.28)
ax2 = ax.twinx()
tp_vals = ds["throughput_rows_per_sec_warm"] / 1e6
ax2.plot(x, tp_vals, color="#2ca02c", marker="s", linewidth=1.8, label="Throughput")
ax2.set_ylabel("Throughput (M rows/s)", color="#2ca02c")
ax2.set_ylim(0, float(tp_vals.max()) * 1.42)
ax2.grid(False)
for i, tp in enumerate(tp_vals):
    ax2.text(i, tp + float(tp_vals.max()) * 0.06, f"{tp:.1f}M/s", ha="center", color="#2ca02c", fontsize=7.5, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88))
ax.set_title("(b) Data Volume Scaling (local[4])")

# (c) Cross-tool comparison (2022-2023, 3.7M rows) with separate Time (s) and RAM (GiB) y-axes
ax = axes[2]
x = np.arange(len(tc))
t_lbls = ["Spark\n(local[4])", "DuckDB\n(4 thr.)", "pandas\n(1 proc.)"]
w = 0.28
gap = 0.06
b1 = ax.bar(x - (w/2 + gap/2), tc["cold_sec"], width=w, color="#ff7f0e", edgecolor="black", linewidth=0.6, label="Cold Time (s)")
ax.set_ylabel("Cold runtime (seconds)", color="#d95f02")
ax.tick_params(axis="y", labelcolor="#d95f02")
ax.set_ylim(0, float(tc["cold_sec"].max()) * 1.35)
for bar in b1:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 0.14, f"{h:.2f}s", ha="center", fontsize=7.0, color="#b84a00", fontweight="bold")

ax2 = ax.twinx()
b2 = ax2.bar(x + (w/2 + gap/2), tc["peak_ram_gb"], width=w, color="#9467bd", edgecolor="black", linewidth=0.6, label="Peak RAM (GiB)")
ax2.set_ylabel("Peak RAM (GiB)", color="#6a3d9a")
ax2.tick_params(axis="y", labelcolor="#6a3d9a")
ax2.set_ylim(0, 4.4)
ax2.grid(False)
for i, bar in enumerate(b2):
    h = bar.get_height()
    if i == 0:
        x_txt, ha_mode = bar.get_x() + 0.06, "left"
    elif i == 1:
        x_txt, ha_mode = bar.get_x() + 0.03, "left"
    else:
        x_txt, ha_mode = bar.get_x() + bar.get_width()/2, "center"
    ax2.text(x_txt, h + 0.12, f"{h:.2f} GiB", ha=ha_mode, fontsize=6.8, color="#542788", fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(t_lbls)
ax.set_title("(c) Cross-Tool Check (3.7M rows)")
max_d = max(float(tc["max_abs_diff_lat_m0"].max()), float(tc["max_abs_diff_lat_m1"].max()), float(tc["max_abs_diff_lat_m2"].max()))
n_m = int(tc["matched_rows_vs_spark"].iloc[0])
ax.text(0.68, 0.56, f"{n_m:,}/{n_m:,} rows matched\nmax |diff| ≤ {max_d:.2e}", transform=ax.transAxes,
        ha="center", va="center", fontsize=7.0, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="gray"))
handles = [b1, b2]
labels = ["Cold Time (s)", "Peak RAM (GiB)"]
ax.legend(handles, labels, frameon=True, loc="upper right", fontsize=7.4)

fig.suptitle("B1 (RQ5): Apache Spark Scalability and Cross-Engine Verification", fontsize=11, fontweight="bold", y=0.985)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.925))
out_path = FIG / "fig_b1_spark_benchmark.png"
fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
print("Saved:", out_path)
plt.close(fig)