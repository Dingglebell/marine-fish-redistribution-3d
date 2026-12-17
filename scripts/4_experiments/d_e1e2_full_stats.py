"""(E1 & E2) - Full statistical trend analysis for OBIS + GREP (1993-2024).

Full statistical trend & thermal-buffering pipeline:
- Reuses `fit_decade_slopes` (OLS + p-value + Theil-Sen) and `apply_bh_fdr` from
  `scripts/3_calcMetricOnBiasCorrectionMethods/h_methods_core.py` for 100% methodological
  alignment with V1 validation.
- Reads frozen thresholds directly from `configuration/project.json`.
- Computes per-(species_id, hemisphere) OLS slopes, p-values, Benjamini-Hochberg FDR q-values,
  and Theil-Sen robust slopes across all three dimensions (Latitude, Depth, Thermal Niche)
  and fixed-baseline ocean warming (RQ3 / E2).
- Quantifies sign reversals, loss/gain of statistical significance after bias correction,
  paired Wilcoxon tests, and stratified breakdowns (Hemisphere, Latitudinal Zone, Class).
- Exports paper-ready CSV tables and provenance JSON to `data/outputs/`.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "3_calcMetricOnBiasCorrectionMethods"))

from h_methods_core import apply_bh_fdr, fit_decade_slopes  # noqa: E402

KM_PER_DEG_LAT = 111.1  # Consistent with d_e1_lat.py (WGS84 mean meridional degree ~111.13 km)
SEED = 2026


def read_spark_parquet(path: Path) -> pd.DataFrame:
    """Read a Spark Parquet file or directory safely, ignoring _SUCCESS and .crc files."""
    if path.is_file():
        return pd.read_parquet(path)
    files = sorted(p for p in path.rglob("*.parquet") if not p.name.startswith("."))
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {path}")
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def filter_eligible_series(
    df: pd.DataFrame,
    min_years: int,
    early_max: int,
    late_min: int,
    min_early: int,
    min_late: int,
) -> pd.DataFrame:
    """Keep (species_id, hemisphere) pairs satisfying frozen temporal coverage thresholds."""
    grp = df.groupby(["species_id", "hemisphere"], observed=True)["year"]
    stats_df = pd.DataFrame(
        {
            "n_years": grp.count(),
            "n_early": grp.apply(lambda s: int((s <= early_max).sum())),
            "n_late": grp.apply(lambda s: int((s >= late_min).sum())),
        }
    ).reset_index()
    ok = stats_df.loc[
        (stats_df["n_years"] >= min_years)
        & (stats_df["n_early"] >= min_early)
        & (stats_df["n_late"] >= min_late),
        ["species_id", "hemisphere"],
    ]
    return df.merge(ok, on=["species_id", "hemisphere"], how="inner")


def bootstrap_median_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    seed: int = SEED,
) -> tuple[float, float]:
    """Non-parametric 95% percentile bootstrap CI for the median across species series."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    meds = np.median(v[idx], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def safe_wilcoxon(values: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test against 0, handling all-zero/small arrays."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    nz = v[v != 0.0]
    if len(nz) < 10:
        return float("nan")
    try:
        res = stats.wilcoxon(nz, alternative="two-sided")
        return float(res[1])  # type: ignore[index]
    except ValueError:
        return float("nan")


def compute_trends_table(
    df: pd.DataFrame,
    metric_cols: dict[str, tuple[str, float]],
) -> pd.DataFrame:
    """Fit OLS (+ p-value + BH-FDR) and Theil-Sen slopes per (species_id, hemisphere)."""
    records = []
    for _, grp in df.groupby(["species_id", "hemisphere"], sort=True, observed=True):
        years = grp["year"].to_numpy(dtype=np.float64)
        row: dict[str, object] = {
            "species_id": int(grp["species_id"].iloc[0]),
            "hemisphere": str(grp["hemisphere"].iloc[0]),
            "n_years": int(len(years)),
        }
        if "n_row" in grp.columns:
            row["total_rows"] = int(grp["n_row"].sum())
        if "n_cell" in grp.columns:
            row["mean_cells_per_year"] = float(grp["n_cell"].mean())

        for label, (col, scale) in metric_cols.items():
            vals = grp[col].to_numpy(dtype=np.float64)
            ols_s, ols_p, ts_s = fit_decade_slopes(years, vals)
            row[f"ols_{label}"] = ols_s * scale
            row[f"pval_{label}"] = ols_p
            row[f"ts_{label}"] = ts_s * scale
        records.append(row)

    out = pd.DataFrame(records)
    for label in metric_cols:
        q = apply_bh_fdr(out[f"pval_{label}"])
        out[f"qval_{label}"] = q
        out[f"sig_raw_{label}"] = out[f"pval_{label}"] < 0.05
        out[f"sig_fdr_{label}"] = out[f"qval_{label}"] < 0.05
    return out


def summarize_dimension(
    df: pd.DataFrame,
    dimension: str,
    unit: str,
    methods: list[tuple[str, str]],
    baseline_label: str,
) -> list[dict[str, object]]:
    """Build E1 summary rows for one dimension across all methods relative to M0."""
    rows = []
    m0_ols = df[f"ols_{baseline_label}"].to_numpy(dtype=np.float64)
    m0_ts = df[f"ts_{baseline_label}"].to_numpy(dtype=np.float64)
    m0_sig_raw = df[f"sig_raw_{baseline_label}"].to_numpy(dtype=bool)
    m0_sig_fdr = df[f"sig_fdr_{baseline_label}"].to_numpy(dtype=bool)
    n_series = len(df)
    n_species = int(df["species_id"].nunique())

    for idx, (label, pretty_name) in enumerate(methods):
        ols = df[f"ols_{label}"].to_numpy(dtype=np.float64)
        ts = df[f"ts_{label}"].to_numpy(dtype=np.float64)
        sig_raw = df[f"sig_raw_{label}"].to_numpy(dtype=bool)
        sig_fdr = df[f"sig_fdr_{label}"].to_numpy(dtype=bool)

        ci_lo, ci_hi = bootstrap_median_ci(ols, seed=SEED + idx)
        ts_ci_lo, ts_ci_hi = bootstrap_median_ci(ts, seed=SEED + 100 + idx)

        rec: dict[str, object] = {
            "dimension": dimension,
            "unit": unit,
            "method_key": label,
            "method": pretty_name,
            "n_series": n_series,
            "n_species": n_species,
            "median_ols": float(np.nanmedian(ols)),
            "ols_ci95_low": ci_lo,
            "ols_ci95_high": ci_hi,
            "ols_p25": float(np.nanpercentile(ols, 25)),
            "ols_p75": float(np.nanpercentile(ols, 75)),
            "mean_ols": float(np.nanmean(ols)),
            "median_theilsen": float(np.nanmedian(ts)),
            "ts_ci95_low": ts_ci_lo,
            "ts_ci95_high": ts_ci_hi,
            "pct_positive_ols": round(float(np.mean(ols > 0) * 100.0), 2),
            "pct_positive_ts": round(float(np.mean(ts > 0) * 100.0), 2),
            "pct_sig_raw_p05": round(float(np.mean(sig_raw) * 100.0), 2),
            "pct_sig_fdr_q05": round(float(np.mean(sig_fdr) * 100.0), 2),
            "wilcoxon_p_vs_zero": safe_wilcoxon(ols),
        }

        if label == baseline_label:
            rec.update(
                {
                    "pct_sign_reversal_ols": 0.0,
                    "pct_sign_reversal_ts": 0.0,
                    "pct_lost_sig_raw_of_m0sig": 0.0,
                    "pct_lost_sig_fdr_of_m0sig": 0.0,
                    "pct_gained_sig_fdr_of_m0nonsig": 0.0,
                    "median_abs_diff_ols": 0.0,
                    "median_abs_diff_ts": 0.0,
                    "wilcoxon_p_vs_m0": float("nan"),
                }
            )
        else:
            n_m0_sig_raw = int(np.sum(m0_sig_raw))
            n_m0_sig_fdr = int(np.sum(m0_sig_fdr))
            n_m0_nonsig_fdr = int(np.sum(~m0_sig_fdr))
            rec.update(
                {
                    "pct_sign_reversal_ols": round(float(np.mean((m0_ols * ols) < 0) * 100.0), 2),
                    "pct_sign_reversal_ts": round(float(np.mean((m0_ts * ts) < 0) * 100.0), 2),
                    "pct_lost_sig_raw_of_m0sig": round(
                        float(np.sum(m0_sig_raw & (~sig_raw)) * 100.0 / n_m0_sig_raw), 2
                    )
                    if n_m0_sig_raw > 0
                    else float("nan"),
                    "pct_lost_sig_fdr_of_m0sig": round(
                        float(np.sum(m0_sig_fdr & (~sig_fdr)) * 100.0 / n_m0_sig_fdr), 2
                    )
                    if n_m0_sig_fdr > 0
                    else float("nan"),
                    "pct_gained_sig_fdr_of_m0nonsig": round(
                        float(np.sum((~m0_sig_fdr) & sig_fdr) * 100.0 / n_m0_nonsig_fdr), 2
                    )
                    if n_m0_nonsig_fdr > 0
                    else float("nan"),
                    "median_abs_diff_ols": float(np.nanmedian(np.abs(ols - m0_ols))),
                    "median_abs_diff_ts": float(np.nanmedian(np.abs(ts - m0_ts))),
                    "wilcoxon_p_vs_m0": safe_wilcoxon(ols - m0_ols),
                }
            )
        rows.append(rec)
    return rows


def summarize_e2_group(
    df: pd.DataFrame,
    group_type: str,
    group_value: str,
) -> list[dict[str, object]]:
    """Compute RQ3 (E2) observed vs fixed-baseline thermal exposure metrics for a subgroup."""
    rows = []
    n_series = len(df)
    if n_series < 5:
        return rows

    base_matched_ols = df["ols_base_matched"].to_numpy(dtype=np.float64)
    base_full32_ols = df["ols_base_full32"].to_numpy(dtype=np.float64)
    base_matched_ts = df["ts_base_matched"].to_numpy(dtype=np.float64)

    for idx, (label, pretty) in enumerate(
        [
            ("m0", "M0 (Uncorrected)"),
            ("m1", "M1 (Grid-Year Balanced)"),
            ("m2", "M2 (Effort-Weighted)"),
            ("m2_cap05", "M2 (Effort-Weighted, cap=0.5)"),
        ]
    ):
        obs_ols = df[f"ols_{label}"].to_numpy(dtype=np.float64)
        obs_ts = df[f"ts_{label}"].to_numpy(dtype=np.float64)
        delta_ols = obs_ols - base_matched_ols
        delta_ts = obs_ts - base_matched_ts
        delta_full32 = obs_ols - base_full32_ols

        d_lo, d_hi = bootstrap_median_ci(delta_ols, seed=SEED + 200 + idx)
        rows.append(
            {
                "group_type": group_type,
                "group_value": group_value,
                "method_key": label,
                "method": pretty,
                "n_series": n_series,
                "n_species": int(df["species_id"].nunique()),
                "median_obs_ols": float(np.nanmedian(obs_ols)),
                "median_base_matched_ols": float(np.nanmedian(base_matched_ols)),
                "median_base_full32_ols": float(np.nanmedian(base_full32_ols)),
                "median_delta_ols": float(np.nanmedian(delta_ols)),
                "delta_ols_ci95_low": d_lo,
                "delta_ols_ci95_high": d_hi,
                "median_delta_ts": float(np.nanmedian(delta_ts)),
                "median_delta_vs_full32_ols": float(np.nanmedian(delta_full32)),
                "pct_obs_warming": round(float(np.mean(obs_ols > 0) * 100.0), 2),
                "pct_base_warming": round(float(np.mean(base_matched_ols > 0) * 100.0), 2),
                "pct_buffered_ols": round(float(np.mean(delta_ols < 0) * 100.0), 2),
                "pct_buffered_ts": round(float(np.mean(delta_ts < 0) * 100.0), 2),
                "wilcoxon_p_delta": safe_wilcoxon(delta_ols),
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    cfg = json.loads((REPO_ROOT / "configuration/project.json").read_text(encoding="utf-8"))
    out_dir = REPO_ROOT / "data/outputs"
    clean_dir = REPO_ROOT / "data/clean"

    min_years = int(cfg["minimum_years"])
    early_max = int(cfg["early_period_years"][1])
    late_min = int(cfg["late_period_years"][0])
    min_early = int(cfg["minimum_years_early"])
    min_late = int(cfg["minimum_years_late"])

    print("[1/5] Loading annual metric tables and species metadata...")
    sp_meta = read_spark_parquet(clean_dir / "eligible_species.parquet")[
        ["species_id", "species", "class", "order", "family", "n_datasets_lat"]
    ].drop_duplicates(subset=["species_id"])

    annual_lat = read_spark_parquet(out_dir / "nd3_annual_lat.parquet")
    annual_depth = read_spark_parquet(out_dir / "nd3_annual_depth.parquet")
    annual_temp = read_spark_parquet(out_dir / "nd3_annual_temp.parquet")
    fixed_base = read_spark_parquet(out_dir / "nd3_annual_fixed_baseline_temp.parquet")

    sp_zone = (
        annual_lat.groupby(["species_id", "hemisphere"], observed=True)["lat_m1"]
        .mean()
        .reset_index(name="mean_abs_lat")
    )
    sp_zone["lat_zone"] = np.where(
        sp_zone["mean_abs_lat"] < 23.5,
        "Tropical",
        np.where(sp_zone["mean_abs_lat"] < 60.0, "Temperate", "Polar"),
    )

    print("[2/5] Fitting OLS, p-value, BH-FDR & Theil-Sen for Latitude...")
    lat_elig = filter_eligible_series(annual_lat, min_years, early_max, late_min, min_early, min_late)
    lat_stats = compute_trends_table(
        lat_elig,
        {
            "m0": ("lat_m0", KM_PER_DEG_LAT),
            "m1": ("lat_m1", KM_PER_DEG_LAT),
            "m2": ("lat_m2", KM_PER_DEG_LAT),
            "m2_cap05": ("lat_m2_cap05", KM_PER_DEG_LAT),
        },
    )
    lat_stats = lat_stats.merge(sp_meta, on="species_id", how="left").merge(
        sp_zone, on=["species_id", "hemisphere"], how="left"
    )
    lat_stats.to_csv(out_dir / "e1_lat_full_stats.csv", index=False)

    print("[3/5] Fitting OLS, p-value, BH-FDR & Theil-Sen for Depth...")
    depth_elig = filter_eligible_series(annual_depth, min_years, early_max, late_min, min_early, min_late)
    depth_stats = compute_trends_table(
        depth_elig,
        {
            "m0_med": ("depth_m0_med", 1.0),
            "m1_med": ("depth_m1_med", 1.0),
            "m2_med": ("depth_m2_med", 1.0),
            "m0_mean": ("depth_m0_mean", 1.0),
            "m1_mean": ("depth_m1_mean", 1.0),
            "m2_mean": ("depth_m2_mean", 1.0),
            "m2_cap05_mean": ("depth_m2_capAtPct05", 1.0),
        },
    )
    depth_stats = depth_stats.merge(sp_meta, on="species_id", how="left").merge(
        sp_zone, on=["species_id", "hemisphere"], how="left"
    )
    depth_stats.to_csv(out_dir / "e1_depth_full_stats.csv", index=False)

    print("[4/5] Fitting OLS, p-value, BH-FDR & Theil-Sen for Temperature + RQ3...")
    temp_joined = annual_temp.merge(
        fixed_base[["species_id", "hemisphere", "year", "fixed_baseline_temp", "n_baseline_voxels"]],
        on=["species_id", "hemisphere", "year"],
        how="inner",
    )
    temp_elig = filter_eligible_series(temp_joined, min_years, early_max, late_min, min_early, min_late)
    temp_stats = compute_trends_table(
        temp_elig,
        {
            "m0": ("temp_m0", 1.0),
            "m1": ("temp_m1", 1.0),
            "m2": ("temp_m2", 1.0),
            "m2_cap05": ("temp_m2_cap05", 1.0),
            "base_matched": ("fixed_baseline_temp", 1.0),
        },
    )

    valid_pairs = temp_stats[["species_id", "hemisphere"]].drop_duplicates()
    fb_sub = fixed_base.merge(valid_pairs, on=["species_id", "hemisphere"], how="inner")
    fb_rows = []
    for _, grp in fb_sub.groupby(["species_id", "hemisphere"], sort=True, observed=True):
        ols_s, ols_p, ts_s = fit_decade_slopes(
            grp["year"].to_numpy(dtype=np.float64),
            grp["fixed_baseline_temp"].to_numpy(dtype=np.float64),
        )
        fb_rows.append(
            {
                "species_id": int(grp["species_id"].iloc[0]),
                "hemisphere": str(grp["hemisphere"].iloc[0]),
                "n_baseline_voxels": int(grp["n_baseline_voxels"].iloc[0]),
                "ols_base_full32": ols_s,
                "pval_base_full32": ols_p,
                "ts_base_full32": ts_s,
            }
        )
    fb_df = pd.DataFrame(fb_rows)
    temp_stats = temp_stats.merge(fb_df, on=["species_id", "hemisphere"], how="left")

    for label in ["m0", "m1", "m2", "m2_cap05"]:
        temp_stats[f"delta_ols_{label}"] = temp_stats[f"ols_{label}"] - temp_stats["ols_base_matched"]
        temp_stats[f"delta_ts_{label}"] = temp_stats[f"ts_{label}"] - temp_stats["ts_base_matched"]
        temp_stats[f"delta_full32_ols_{label}"] = temp_stats[f"ols_{label}"] - temp_stats["ols_base_full32"]

    temp_stats = temp_stats.merge(sp_meta, on="species_id", how="left").merge(
        sp_zone, on=["species_id", "hemisphere"], how="left"
    )
    temp_stats.to_csv(out_dir / "e1_e2_temp_full_stats.csv", index=False)

    print("[5/5] Building E1 global summary and E2 (RQ3) stratified breakdown...")
    e1_rows = []
    e1_rows.extend(
        summarize_dimension(
            lat_stats,
            "Latitude",
            "km/decade",
            [
                ("m0", "M0 (Uncorrected)"),
                ("m1", "M1 (Grid-Year Balanced)"),
                ("m2", "M2 (Effort-Weighted)"),
                ("m2_cap05", "M2 (Effort-Weighted, cap=0.5)"),
            ],
            baseline_label="m0",
        )
    )
    e1_rows.extend(
        summarize_dimension(
            depth_stats,
            "Depth (Median)",
            "m/decade",
            [
                ("m0_med", "M0 (Uncorrected)"),
                ("m1_med", "M1 (Grid-Year Balanced)"),
                ("m2_med", "M2 (Effort-Weighted)"),
            ],
            baseline_label="m0_med",
        )
    )
    e1_rows.extend(
        summarize_dimension(
            depth_stats,
            "Depth (Mean sensitivity)",
            "m/decade",
            [
                ("m0_mean", "M0 (Uncorrected)"),
                ("m1_mean", "M1 (Grid-Year Balanced)"),
                ("m2_mean", "M2 (Effort-Weighted)"),
                ("m2_cap05_mean", "M2 (Effort-Weighted, cap=0.5)"),
            ],
            baseline_label="m0_mean",
        )
    )
    e1_rows.extend(
        summarize_dimension(
            temp_stats,
            "Thermal Niche",
            "degC/decade",
            [
                ("m0", "M0 (Uncorrected)"),
                ("m1", "M1 (Grid-Year Balanced)"),
                ("m2", "M2 (Effort-Weighted)"),
                ("m2_cap05", "M2 (Effort-Weighted, cap=0.5)"),
            ],
            baseline_label="m0",
        )
    )
    e1_summary = pd.DataFrame(e1_rows)
    e1_summary.to_csv(out_dir / "e1_global_summary.csv", index=False)

    e1_strat_rows = []
    for dim_name, unit, sdf, m0_c, m1_c, m2_c in [
        ("Latitude", "km/decade", lat_stats, "m0", "m1", "m2"),
        ("Depth (Median)", "m/decade", depth_stats, "m0_med", "m1_med", "m2_med"),
        ("Thermal Niche", "degC/decade", temp_stats, "m0", "m1", "m2"),
    ]:
        for col_grp, gtype in [("hemisphere", "Hemisphere"), ("lat_zone", "Latitudinal Zone"), ("class", "Class")]:
            for gval, sub in sdf.groupby(col_grp, observed=True):
                if len(sub) < 10:
                    continue
                for mk, mp in [(m0_c, "M0"), (m1_c, "M1"), (m2_c, "M2")]:
                    vals = sub[f"ols_{mk}"].to_numpy(dtype=np.float64)
                    ts_vals = sub[f"ts_{mk}"].to_numpy(dtype=np.float64)
                    lo, hi = bootstrap_median_ci(vals, n_boot=1000, seed=SEED)
                    e1_strat_rows.append(
                        {
                            "dimension": dim_name,
                            "unit": unit,
                            "group_type": gtype,
                            "group_value": str(gval),
                            "method": mp,
                            "n_series": int(len(sub)),
                            "median_ols": float(np.nanmedian(vals)),
                            "ols_ci95_low": lo,
                            "ols_ci95_high": hi,
                            "median_theilsen": float(np.nanmedian(ts_vals)),
                            "pct_positive_ols": round(float(np.mean(vals > 0) * 100.0), 2),
                            "pct_sig_fdr_q05": round(float(np.mean(sub[f"sig_fdr_{mk}"]) * 100.0), 2),
                        }
                    )
    pd.DataFrame(e1_strat_rows).to_csv(out_dir / "e1_stratified_summary.csv", index=False)

    e2_rows = []
    e2_rows.extend(summarize_e2_group(temp_stats, "Global", "All Marine Fishes"))
    for col_grp, gtype in [("hemisphere", "Hemisphere"), ("lat_zone", "Latitudinal Zone"), ("class", "Class")]:
        for gval, sub in temp_stats.groupby(col_grp, observed=True):
            if len(sub) >= 10:
                e2_rows.extend(summarize_e2_group(sub, gtype, str(gval)))
    e2_summary = pd.DataFrame(e2_rows)
    e2_summary.to_csv(out_dir / "e2_rq3_summary.csv", index=False)

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "script": "scripts/4_experiments/d_e1e2_full_stats.py",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "km_per_deg_lat": KM_PER_DEG_LAT,
        "frozen_thresholds": {
            "analysis_years": cfg["analysis_years"],
            "early_period_years": cfg["early_period_years"],
            "late_period_years": cfg["late_period_years"],
            "minimum_years": min_years,
            "minimum_years_early": min_early,
            "minimum_years_late": min_late,
        },
        "series_counts": {
            "latitude_series": int(len(lat_stats)),
            "latitude_species": int(lat_stats["species_id"].nunique()),
            "depth_series": int(len(depth_stats)),
            "depth_species": int(depth_stats["species_id"].nunique()),
            "temp_rq3_series": int(len(temp_stats)),
            "temp_rq3_species": int(temp_stats["species_id"].nunique()),
        },
        "outputs": [
            "data/outputs/e1_lat_full_stats.csv",
            "data/outputs/e1_depth_full_stats.csv",
            "data/outputs/e1_e2_temp_full_stats.csv",
            "data/outputs/e1_global_summary.csv",
            "data/outputs/e1_stratified_summary.csv",
            "data/outputs/e2_rq3_summary.csv",
        ],
        "elapsed_seconds": elapsed,
    }
    (out_dir / "e1_e2_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== E1 GLOBAL SUMMARY (OLS + THEIL-SEN + BH-FDR) ===")
    cols_show = [
        "dimension",
        "method_key",
        "n_series",
        "median_ols",
        "median_theilsen",
        "pct_sig_fdr_q05",
        "pct_sign_reversal_ols",
        "pct_lost_sig_fdr_of_m0sig",
        "median_abs_diff_ols",
    ]
    print(e1_summary[cols_show].to_string(index=False))

    print("\n=== E2 (RQ3) THERMAL BUFFERING SUMMARY (M2) ===")
    e2_m2 = e2_summary.loc[e2_summary["method_key"] == "m2", [
        "group_type",
        "group_value",
        "n_series",
        "median_obs_ols",
        "median_base_matched_ols",
        "median_delta_ols",
        "delta_ols_ci95_low",
        "delta_ols_ci95_high",
        "pct_buffered_ols",
        "wilcoxon_p_delta",
    ]]
    print(e2_m2.to_string(index=False))
    print(f"\nSaved all E1 & E2 CSV outputs + e1_e2_run_meta.json in {elapsed} s.")


if __name__ == "__main__":
    main()
