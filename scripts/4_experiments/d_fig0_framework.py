"""Reproducible generator for Fig. 1 (Methodological Framework, vector PDF + 300 DPI PNG).

Generates a minimalist, two-band publication schematic using neutral charcoal/gray
typography and Lato sans-serif (matching PNAS / Nature / IEEE figure conventions):
  (a) Distributed data integration pipeline in Apache Spark
  (b) 3D redistribution metrics, M0/M1/M2 grid-cell weighting intuition, and trend inference
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_PNG = ROOT / "data/outputs/figures/fig_0_framework_overview.png"
PAPER_PNG = ROOT / "paper/figures/fig_0_framework_overview.png"
PAPER_PDF = ROOT / "paper/figures/fig_0_framework_overview.pdf"

# Neutral publication monochrome palette (pure black / charcoal / neutral gray)
C_INK = "#111111"        # Primary black ink
C_DARK = "#2b2b2b"       # Secondary charcoal text
C_SUB = "#595959"        # Muted neutral gray text
C_RULE = "#8c8c8c"       # Outer structural frame borders
C_LIGHT_RULE = "#d4d4d4" # Inner dividers and gridlines
C_FILL = "#fafafa"       # Subtle light neutral panel tint
C_HEADER = "#f0f0f0"     # Neutral light-gray header strip

# Shared colorblind- & grayscale-safe Editorial Hierarchy palette (M0/M1/M2)
C_M0 = "#94A3B8"         # Cool slate (M0: uncorrected baseline)
C_M1 = "#3B82A6"         # Ocean steel blue (M1: grid-year balanced)
C_M2 = "#0F6B5E"         # Deep editorial teal (M2: target-group weighted)

FIG_W = 11.0
FIG_H = 4.45


def draw_rect(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "white",
    ec: str = C_RULE,
    lw: float = 0.80,
    ls: str = "-",
    zorder: int = 2,
) -> None:
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
            zorder=zorder,
        )
    )


def draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = C_DARK,
    lw: float = 1.20,
    ms: float = 10.0,
    zorder: int = 6,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x1, y1),
            arrowstyle="-|>",
            mutation_scale=ms,
            color=color,
            linewidth=lw,
            shrinkA=0,
            shrinkB=0,
            zorder=zorder,
        )
    )


def draw_fish(
    ax: plt.Axes,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: str,
) -> None:
    """Minimalist geometric fish silhouette facing right."""
    t = np.linspace(0, 2 * np.pi, 48)
    bx = cx + rx * np.cos(t)
    by = cy + ry * np.sin(t)
    ax.fill(bx, by, color=color, zorder=6)
    tail = Polygon(
        [
            (cx - rx * 0.82, cy),
            (cx - rx * 1.48, cy + ry * 0.92),
            (cx - rx * 1.48, cy - ry * 0.92),
        ],
        closed=True,
        facecolor=color,
        edgecolor="none",
        zorder=6,
    )
    ax.add_patch(tail)
    ax.plot(cx + rx * 0.44, cy + ry * 0.16, "o", color="white", markersize=1.8, zorder=7)


def draw_square_grid(
    ax: plt.Axes,
    cx: float,
    cy: float,
    side_in: float,
    color: str,
    mode: str,
) -> None:
    """True geometric 3x3 square grid illustrating M0, M1, and M2 weighting."""
    gw = side_in / FIG_W
    gh = side_in / FIG_H
    gx = cx - gw / 2.0
    gy = cy - gh / 2.0

    draw_rect(ax, gx, gy, gw, gh, fc="white", ec=C_RULE, lw=0.72, zorder=3)
    cw, ch = gw / 3.0, gh / 3.0
    draw_rect(ax, gx + 2 * cw, gy + 2 * ch, cw, ch, fc="#efefef", ec="none", lw=0, zorder=3.5)

    for k in (1, 2):
        ax.plot([gx + k * cw, gx + k * cw], [gy, gy + gh], color=C_LIGHT_RULE, lw=0.68, zorder=4)
        ax.plot([gx, gx + gw], [gy + k * ch, gy + k * ch], color=C_LIGHT_RULE, lw=0.68, zorder=4)

    c_bl = (gx + 0.5 * cw, gy + 0.5 * ch)
    c_mid = (gx + 1.5 * cw, gy + 1.5 * ch)
    c_tr = (gx + 2.5 * cw, gy + 2.5 * ch)

    cluster_offsets = [
        (-0.22 * cw, 0.17 * ch),
        (0.03 * cw, 0.25 * ch),
        (0.24 * cw, 0.08 * ch),
        (-0.15 * cw, -0.19 * ch),
        (0.17 * cw, -0.18 * ch),
    ]

    if mode == "M0":
        ax.plot(*c_bl, "o", color=color, ms=4.6, mec="#64748b", mew=0.45, zorder=5)
        ax.plot(*c_mid, "o", color=color, ms=4.6, mec="#64748b", mew=0.45, zorder=5)
        for dx, dy in cluster_offsets:
            ax.plot(c_tr[0] + dx, c_tr[1] + dy, "o", color=color, ms=4.6, mec="#64748b", mew=0.45, zorder=5)
    elif mode == "M1":
        for pt in (c_bl, c_mid, c_tr):
            ax.plot(*pt, "o", color=color, ms=5.8, mew=0, zorder=5)
    elif mode == "M2":
        ax.plot(*c_bl, "o", color=color, ms=7.8, mew=0, zorder=5)
        ax.plot(*c_mid, "o", color=color, ms=5.4, mew=0, zorder=5)
        for dx, dy in cluster_offsets:
            ax.plot(c_tr[0] + dx, c_tr[1] + dy, "o", color=color, ms=2.6, mew=0, zorder=5)


def register_preferred_fonts() -> None:
    """Register system Lato TTF fonts if available (graceful fallback on other OSes)."""
    lato_dir = Path("/usr/share/fonts/truetype/lato")
    if lato_dir.is_dir():
        for name in ("Lato-Regular.ttf", "Lato-Bold.ttf", "Lato-Italic.ttf", "Lato-BoldItalic.ttf"):
            fp = lato_dir / name
            if fp.is_file():
                fm.fontManager.addfont(str(fp))


def main() -> None:
    register_preferred_fonts()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Lato", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Lato",
        "mathtext.it": "Lato:italic",
        "mathtext.bf": "Lato:bold",
        "mathtext.cal": "Lato:italic",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    })

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ==========================================================================
    # BAND (a): DISTRIBUTED DATA INTEGRATION PIPELINE (y: 0.61 -> 0.985)
    # ==========================================================================
    ax.text(
        0.012, 0.968,
        "(a) Multi-Source Data Integration Pipeline (1993–2024)",
        fontsize=10.6, fontweight="bold", color=C_INK, va="center",
    )

    top_y, top_h = 0.610, 0.330
    hdr_h = 0.056
    body_top = top_y + top_h - hdr_h  # 0.884
    body_h = top_h - hdr_h            # 0.274

    # Stage 1: Open Data Sources (exact symmetric top/bottom padding = 0.016)
    s1_x, s1_w = 0.012, 0.314
    draw_rect(ax, s1_x, top_y, s1_w, top_h, fc=C_FILL, ec=C_RULE, lw=0.80)
    draw_rect(ax, s1_x, body_top, s1_w, hdr_h, fc=C_HEADER, ec=C_RULE, lw=0.80, zorder=2.5)
    ax.text(
        s1_x + s1_w / 2, body_top + hdr_h / 2,
        "Open-Access Marine Data Inputs",
        fontsize=9.3, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3,
    )

    sources = [
        ("OBIS Occurrences", "Global presence-only marine fish archive"),
        ("Copernicus GREP", "Monthly 3D ocean potential temperature"),
        ("FISHGLOB Surveys", "Standardized bottom-trawl hauls with absences"),
    ]
    pad_v = 0.016
    row_gap = 0.013
    row_h = (body_h - 2 * pad_v - 2 * row_gap) / 3.0  # 0.072 exactly
    for idx, (title, desc) in enumerate(sources):
        ry = body_top - pad_v - row_h - idx * (row_h + row_gap)
        draw_rect(ax, s1_x + 0.011, ry, s1_w - 0.022, row_h, fc="white", ec=C_LIGHT_RULE, lw=0.72, zorder=3)
        ax.text(
            s1_x + 0.021, ry + row_h * 0.68, title,
            fontsize=8.7, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4,
        )
        ax.text(
            s1_x + 0.021, ry + row_h * 0.27, desc,
            fontsize=8.0, color=C_DARK, ha="left", va="center", zorder=4,
        )

    draw_arrow(ax, s1_x + s1_w + 0.004, top_y + body_h / 2, 0.354, top_y + body_h / 2, color=C_DARK)

    # Stage 2: Out-of-Core Apache Spark Pipeline (clean 4 steps, airy spacing)
    s2_x, s2_w = 0.358, 0.330
    draw_rect(ax, s2_x, top_y, s2_w, top_h, fc="white", ec=C_DARK, lw=0.90)
    draw_rect(ax, s2_x, body_top, s2_w, hdr_h, fc="#e8e8e8", ec=C_DARK, lw=0.90, zorder=2.5)
    ax.text(
        s2_x + s2_w / 2, body_top + hdr_h / 2,
        "Out-of-Core Apache Spark Pipeline",
        fontsize=9.3, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3,
    )

    steps = [
        ("1.", "Two-tier spatial and vertical quality control"),
        ("2.", "0.25° gridding and 3D OBIS-masked GREP join"),
        ("3.", "Target-group effort counting across 7 fish classes"),
        ("4.", "Balanced species–hemisphere filtering (≥15 yr)"),
    ]
    step_ys = [0.838, 0.778, 0.718, 0.658]
    for (num, text), sy in zip(steps, step_ys):
        ax.text(s2_x + 0.017, sy, num, fontsize=8.6, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4)
        ax.text(s2_x + 0.038, sy, text, fontsize=8.4, color=C_DARK, ha="left", va="center", zorder=4)

    draw_arrow(ax, s2_x + s2_w + 0.004, top_y + body_h / 2, 0.716, top_y + body_h / 2, color=C_DARK)

    # Stage 3: Analysis-Ready Outputs (symmetric 2 cards, uniform dark text, generous line spacing)
    s3_x, s3_w = 0.720, 0.268
    draw_rect(ax, s3_x, top_y, s3_w, top_h, fc=C_FILL, ec=C_RULE, lw=0.80)
    draw_rect(ax, s3_x, body_top, s3_w, hdr_h, fc=C_HEADER, ec=C_RULE, lw=0.80, zorder=2.5)
    ax.text(
        s3_x + s3_w / 2, body_top + hdr_h / 2,
        "Analysis-Ready Outputs",
        fontsize=9.3, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3,
    )

    out_gap = 0.014
    out_h = (body_h - 2 * pad_v - out_gap) / 2.0  # 0.114 exactly
    out_cards = [
        (
            "Global Redistribution Panels",
            "Latitude (4,359) & depth (2,273) series",
            "Thermal niche & baseline (2,003 series)",
        ),
        (
            "Validation & Benchmark Inputs",
            "Degraded trawl & simulation regimes",
            "Cross-engine verification slices",
        ),
    ]
    for idx, (ctitle, cline1, cline2) in enumerate(out_cards):
        cy_bot = body_top - pad_v - out_h - idx * (out_h + out_gap)
        draw_rect(ax, s3_x + 0.012, cy_bot, s3_w - 0.024, out_h, fc="white", ec=C_LIGHT_RULE, lw=0.72, zorder=3)
        ax.text(
            s3_x + 0.022, cy_bot + out_h * 0.77, ctitle,
            fontsize=8.7, fontweight="bold", color=C_INK, ha="left", va="center", zorder=4,
        )
        ax.text(
            s3_x + 0.022, cy_bot + out_h * 0.45, cline1,
            fontsize=8.0, color=C_DARK, ha="left", va="center", zorder=4,
        )
        ax.text(
            s3_x + 0.022, cy_bot + out_h * 0.18, cline2,
            fontsize=8.0, color=C_DARK, ha="left", va="center", zorder=4,
        )

    # Subtle neutral divider between Band (a) and Band (b)
    ax.plot([0.012, 0.988], [0.580, 0.580], color=C_LIGHT_RULE, lw=0.75, zorder=1)

    # ==========================================================================
    # BAND (b): 3D METRICS, SAMPLING-BIAS ESTIMATORS & INFERENCE (y: 0.02 -> 0.56)
    # ==========================================================================
    ax.text(
        0.012, 0.553,
        "(b) 3D Redistribution Metrics, Sampling-Bias Estimators, and Statistical Inference",
        fontsize=10.6, fontweight="bold", color=C_INK, va="center",
    )

    band_y = 0.020
    band_h = 0.502

    # --- Module B1: 3D Metrics & Thermal Contrast ---
    b1_x, b1_w = 0.012, 0.280
    draw_rect(ax, b1_x, band_y, b1_w, band_h, fc="white", ec=C_RULE, lw=0.80)
    draw_rect(ax, b1_x, band_y + band_h - hdr_h, b1_w, hdr_h, fc=C_HEADER, ec=C_RULE, lw=0.80, zorder=2.5)
    ax.text(
        b1_x + b1_w / 2, band_y + band_h - hdr_h / 2,
        "3D Metrics & Thermal Contrast",
        fontsize=9.1, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3,
    )

    # Neutral monochrome 3-layer ocean depth gradient
    wc_x, wc_w = b1_x + 0.013, b1_w - 0.026
    draw_rect(ax, wc_x, 0.344, wc_w, 0.114, fc="#f6f6f6", ec="none", lw=0, zorder=2)
    draw_rect(ax, wc_x, 0.234, wc_w, 0.110, fc="#ebebeb", ec="none", lw=0, zorder=2)
    draw_rect(ax, wc_x, 0.132, wc_w, 0.102, fc="#dfdfdf", ec="none", lw=0, zorder=2)
    draw_rect(ax, wc_x, 0.132, wc_w, 0.326, fc="none", ec=C_LIGHT_RULE, lw=0.70, zorder=3)

    ax.text(wc_x + wc_w - 0.006, 0.443, "Surface", fontsize=7.2, style="italic", color=C_SUB, ha="right", va="center", zorder=4)
    ax.text(wc_x + 0.006, 0.146, "Deeper water column", fontsize=7.2, style="italic", color=C_SUB, ha="left", va="center", zorder=4)

    # Fixed 5-yr baseline footprint (clean charcoal dashed outline)
    draw_rect(ax, wc_x + 0.011, 0.268, 0.068, 0.122, fc="none", ec=C_SUB, lw=1.05, ls="--", zorder=4)
    ax.text(
        wc_x + 0.045, 0.398, "Initial 5-yr\nfootprint",
        fontsize=7.4, fontweight="bold", color=C_DARK, ha="center", va="bottom", linespacing=1.08, zorder=6,
    )
    draw_fish(ax, wc_x + 0.046, 0.328, 0.0115, 0.0135, "#787878")

    # Poleward & Deepening arrows in crisp charcoal
    draw_arrow(ax, wc_x + 0.068, 0.330, wc_x + 0.174, 0.330, color=C_INK, lw=1.25, ms=9.5)
    ax.text(
        wc_x + 0.134, 0.346, "Poleward\n(km/decade)",
        fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="bottom", linespacing=1.08, zorder=6,
    )
    draw_arrow(ax, wc_x + 0.174, 0.324, wc_x + 0.174, 0.224, color=C_INK, lw=1.25, ms=9.5)
    ax.text(
        wc_x + 0.181, 0.276, "Depth\n(m/decade)",
        fontsize=7.4, fontweight="bold", color=C_INK, ha="left", va="center", linespacing=1.08, zorder=6,
    )
    draw_fish(ax, wc_x + 0.174, 0.196, 0.0125, 0.0135, C_DARK)
    ax.text(
        wc_x + 0.174, 0.159, "Observed centroid",
        fontsize=7.5, fontweight="bold", color=C_INK, ha="center", va="center", zorder=6,
    )

    # Clean monochrome formula footer
    ax.text(
        b1_x + b1_w / 2, 0.092,
        r"Realized thermal exposure ($\theta$) vs. fixed baseline:",
        fontsize=7.7, color=C_SUB, ha="center", va="center",
    )
    ax.text(
        b1_x + b1_w / 2, 0.050,
        r"$\Delta T = \mathrm{Slope}_{\mathrm{obs}} - \mathrm{Slope}_{\mathrm{base}}$  (°C/decade)",
        fontsize=8.0, color=C_INK, ha="center", va="center",
    )

    draw_arrow(ax, b1_x + b1_w + 0.004, band_y + (band_h - hdr_h) / 2, 0.314, band_y + (band_h - hdr_h) / 2, color=C_DARK)

    # --- Module B2: Three Sampling-Bias Estimators ---
    b2_x, b2_w = 0.318, 0.432
    draw_rect(ax, b2_x, band_y, b2_w, band_h, fc="white", ec=C_RULE, lw=0.80)
    draw_rect(ax, b2_x, band_y + band_h - hdr_h, b2_w, hdr_h, fc=C_HEADER, ec=C_RULE, lw=0.80, zorder=2.5)
    ax.text(
        b2_x + b2_w / 2, band_y + band_h - hdr_h / 2,
        "Sampling-Bias Estimators (0.25° Grid × Year)",
        fontsize=9.1, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3,
    )

    est_specs = [
        ("M0", "Uncorrected", C_M0, "Equal row weight", r"$w_i = 1$", "M0"),
        ("M1", "Grid–Year Balanced", C_M1, "One value per cell", "Equal cell weight", "M1"),
        ("M2", "Target-Group Weighted", C_M2, "Inverse effort weight", r"$w_i = \min(1/E_{g,t},\, w_{\max})$", "M2"),
    ]
    card_w = 0.133
    card_gap = 0.008
    first_x = b2_x + (b2_w - 3 * card_w - 2 * card_gap) / 2.0

    for idx, (code, name, col, sub1, sub2, mode) in enumerate(est_specs):
        cx_left = first_x + idx * (card_w + card_gap)
        cx_mid = cx_left + card_w / 2.0
        draw_rect(ax, cx_left, 0.044, card_w, 0.412, fc=C_FILL, ec=C_LIGHT_RULE, lw=0.72, zorder=2.5)
        draw_rect(ax, cx_left, 0.456 - 0.009, card_w, 0.009, fc=col, ec="none", lw=0, zorder=3)

        ax.text(cx_mid, 0.419, code, fontsize=9.2, fontweight="bold", color=C_INK, ha="center", va="center", zorder=4)
        ax.text(cx_mid, 0.383, name, fontsize=7.6, color=C_DARK, ha="center", va="center", zorder=4)

        draw_square_grid(ax, cx_mid, 0.244, side_in=0.92, color=col, mode=mode)

        ax.text(cx_mid, 0.106, sub1, fontsize=7.6, color=C_SUB, ha="center", va="center", zorder=4)
        ax.text(cx_mid, 0.068, sub2, fontsize=7.6, color=C_INK, ha="center", va="center", zorder=4)

    draw_arrow(ax, b2_x + b2_w + 0.004, band_y + (band_h - hdr_h) / 2, 0.772, band_y + (band_h - hdr_h) / 2, color=C_DARK)

    # --- Module B3: Trend & Uncertainty Inference ---
    b3_x, b3_w = 0.776, 0.212
    draw_rect(ax, b3_x, band_y, b3_w, band_h, fc="white", ec=C_RULE, lw=0.80)
    draw_rect(ax, b3_x, band_y + band_h - hdr_h, b3_w, hdr_h, fc=C_HEADER, ec=C_RULE, lw=0.80, zorder=2.5)
    ax.text(
        b3_x + b3_w / 2, band_y + band_h - hdr_h / 2,
        "Trend & Uncertainty",
        fontsize=9.1, fontweight="bold", color=C_INK, ha="center", va="center", zorder=3,
    )

    ax_reg = fig.add_axes([0.808, 0.280, 0.165, 0.164])
    yrs_s = np.linspace(0, 1, 9)
    rng = np.random.default_rng(7)
    pts_y = 0.34 + 0.32 * yrs_s + rng.normal(0, 0.075, size=len(yrs_s))
    slope_fit, intercept_fit = np.polyfit(yrs_s, pts_y, 1)
    y_fit = intercept_fit + slope_fit * yrs_s
    ax_reg.fill_between(yrs_s, y_fit - 0.10, y_fit + 0.10, color="#d9d9d9", alpha=0.65, zorder=2)
    ax_reg.plot(yrs_s, y_fit, color=C_INK, lw=1.5, zorder=4)
    ax_reg.scatter(yrs_s, pts_y, s=18, color=C_DARK, edgecolors="white", linewidths=0.4, zorder=5)
    ax_reg.set_xlim(-0.08, 1.08)
    ax_reg.set_ylim(0.12, 0.90)
    ax_reg.set_xticks([0.0, 1.0])
    ax_reg.set_xticklabels(["1993", "2024"], fontsize=7.6, color=C_DARK)
    ax_reg.set_yticks([])
    ax_reg.set_ylabel("Metric", fontsize=7.8, color=C_DARK, labelpad=3)
    ax_reg.tick_params(axis="x", length=2.5, pad=3, color=C_RULE)
    for sp in ("top", "right"):
        ax_reg.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_reg.spines[sp].set_color(C_RULE)
        ax_reg.spines[sp].set_linewidth(0.75)
    ax_reg.set_facecolor("white")

    ax.plot([b3_x + 0.012, b3_x + b3_w - 0.012], [0.214, 0.214], color=C_LIGHT_RULE, lw=0.65, zorder=3)

    inf_rows = [
        ("Slopes:", "OLS & Theil–Sen (10×)"),
        ("Tests:", "BH-FDR (q < 0.05), Wilcoxon"),
        ("95% CI:", "Species & Dataset-Cluster"),
    ]
    inf_ys = [0.172, 0.118, 0.064]
    for (k_lbl, v_lbl), iy in zip(inf_rows, inf_ys):
        ax.text(b3_x + 0.011, iy, k_lbl, fontsize=7.6, fontweight="bold", color=C_INK, ha="left", va="center")
        ax.text(b3_x + 0.059, iy, v_lbl, fontsize=7.4, color=C_DARK, ha="left", va="center")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    PAPER_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(PAPER_PNG, dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(PAPER_PDF, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"Saved redesigned Fig. 1 -> {OUT_PNG}, {PAPER_PNG}, {PAPER_PDF}")


if __name__ == "__main__":
    main()
