"""Core distribution metrics, M0/M1/M2 bias correction, trends & bootstrap CI.

Core methodological estimators:
- Three distribution metrics per (species, region, year):
  1. Latitude centroid (weighted mean of lat; optionally poleward |lat| or km/decade)
  2. Representative depth (weighted median of depth_m; plus weighted mean for sensitivity)
  3. Realized thermal niche (weighted mean of temperature thetao_mean / sbt)
  4. Fixed-baseline thermal warming (RQ3 reference trend on initial species footprint)
- Three sampling-bias methods on the exact same input domain:
  - M0: Uncorrected baseline (w_i = 1)
  - M1: Spatio-temporal balancing (unique grid-cell x year presence in repeatedly sampled domain)
  - M2: Target-group effort weighting (w_i = 1 / E_{g,t} with percentile weight cap)
- Trend estimators: OLS & Theil-Sen (scaled to /decade), Cluster Bootstrap 95% CI, BH-FDR.
- Includes PySpark DataFrame helpers for executing identical M0/M1/M2 on global OBIS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

KM_PER_DEG_LAT = 111.32


@dataclass(frozen=True)
class TrendEstimate:
    slope_ols_per_decade: float
    pvalue_ols: float
    slope_theilsen_per_decade: float
    ci95_low: float
    ci95_high: float
    n_years: int
    n_records: int
    n_clusters: int


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    return float(np.sum(v * w) / np.sum(w))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v_sorted = v[order]
    w_sorted = w[order]
    cum_w = np.cumsum(w_sorted)
    cutoff = 0.5 * cum_w[-1]
    idx = int(np.searchsorted(cum_w, cutoff))
    idx = min(idx, len(v_sorted) - 1)
    return float(v_sorted[idx])


def fit_decade_slopes(years: np.ndarray, values: np.ndarray) -> tuple[float, float, float]:
    """Return (ols_slope_per_decade, ols_pvalue, theilsen_slope_per_decade)."""
    mask = np.isfinite(years) & np.isfinite(values)
    x = years[mask].astype(np.float64)
    y = values[mask].astype(np.float64)
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan"), float("nan"), float("nan")

    ols = stats.linregress(x, y)
    ts_slope = float(stats.theilslopes(y, x).slope)
    return float(ols.slope * 10.0), float(ols.pvalue), float(ts_slope * 10.0)


def apply_bh_fdr(pvalues: Iterable[float]) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR adjustment, preserving NaNs."""
    p = np.asarray(list(pvalues), dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if np.any(valid):
        _, q_valid, _, _ = multipletests(p[valid], method="fdr_bh")
        q[valid] = q_valid
    return q


def compute_target_group_effort(
    target_df: pd.DataFrame,
    event_col: str | None = "haul_id",
    grid_lat_col: str = "grid_lat",
    grid_lon_col: str = "grid_lon",
    year_col: str = "year",
) -> pd.DataFrame:
    """Compute target-group sampling effort E_{g,t} per (grid_lat, grid_lon, year).

    Uses distinct events/hauls if `event_col` is present, otherwise total record count.
    """
    group_cols = [grid_lat_col, grid_lon_col, year_col]
    if event_col and event_col in target_df.columns:
        effort = (
            target_df.groupby(group_cols, observed=True)[event_col]
            .nunique()
            .reset_index(name="effort")
        )
    else:
        effort = target_df.groupby(group_cols, observed=True).size().reset_index(name="effort")
    effort["effort"] = effort["effort"].astype(np.float64)
    return effort


def identify_common_grid_cells(
    effort_df: pd.DataFrame,
    grid_lat_col: str = "grid_lat",
    grid_lon_col: str = "grid_lon",
    year_col: str = "year",
    split_year: float | None = None,
) -> pd.DataFrame:
    """Identify grid cells sampled in BOTH the first half and second half of the time span."""
    if effort_df.empty:
        return effort_df[[grid_lat_col, grid_lon_col]].drop_duplicates()

    if split_year is None:
        split_year = 0.5 * (float(effort_df[year_col].min()) + float(effort_df[year_col].max()))

    early = effort_df.loc[effort_df[year_col] <= split_year, [grid_lat_col, grid_lon_col]].drop_duplicates()
    late = effort_df.loc[effort_df[year_col] > split_year, [grid_lat_col, grid_lon_col]].drop_duplicates()
    common = early.merge(late, on=[grid_lat_col, grid_lon_col], how="inner")
    return common


def compute_annual_series(
    obs_df: pd.DataFrame,
    effort_df: pd.DataFrame | None,
    method: str,
    value_col: str,
    stat: str = "mean",
    effort_cap_quantile: float = 0.95,
    common_cells: pd.DataFrame | None = None,
    grid_lat_col: str = "grid_lat",
    grid_lon_col: str = "grid_lon",
    year_col: str = "year",
) -> pd.DataFrame:
    """Compute annual distribution metric series under M0, M1, or M2.

    Parameters
    ----------
    obs_df : DataFrame
        Species presence records with `[year_col, grid_lat_col, grid_lon_col, value_col]`.
    effort_df : DataFrame or None
        Target-group effort E_{g,t} with `[grid_lat_col, grid_lon_col, year_col, 'effort']`.
        Required for M2.
    method : {'M0', 'M1', 'M2'}
        Sampling-bias correction method.
    value_col : str
        Metric column (`lat`, `depth_m`, `thetao_mean`, `sbt`, etc.).
    stat : {'mean', 'median'}
        Weighted mean (for latitude, temperature) or weighted median (for depth).
    effort_cap_quantile : float
        Upper quantile cap on inverse-effort weights in M2 (e.g., 0.95 or 0.99).
    common_cells : DataFrame or None
        Optional repeatedly-sampled grid cells used by M1 to control spatial domain expansion.
    """
    df = obs_df.dropna(subset=[year_col, grid_lat_col, grid_lon_col, value_col]).copy()
    if df.empty:
        return pd.DataFrame(columns=[year_col, "metric_value", "n_used"])

    agg_fn = weighted_mean if stat == "mean" else weighted_median

    if method == "M0":
        df["_w"] = 1.0
    elif method == "M1":
        if common_cells is not None and not common_cells.empty:
            restricted = df.merge(common_cells, on=[grid_lat_col, grid_lon_col], how="inner")
            if restricted[year_col].nunique() >= 3:
                df = restricted
        # Deduplicate to unique (grid_lat, grid_lon, year) presence
        if stat == "median":
            df = (
                df.groupby([year_col, grid_lat_col, grid_lon_col], observed=True)[value_col]
                .median()
                .reset_index()
            )
        else:
            df = (
                df.groupby([year_col, grid_lat_col, grid_lon_col], observed=True)[value_col]
                .mean()
                .reset_index()
            )
        df["_w"] = 1.0
    elif method == "M2":
        if effort_df is None or effort_df.empty:
            raise ValueError("M2 requires target-group effort_df.")
        df = df.merge(
            effort_df[[grid_lat_col, grid_lon_col, year_col, "effort"]],
            on=[grid_lat_col, grid_lon_col, year_col],
            how="inner",
        )
        df = df.loc[df["effort"] > 0].copy()
        if df.empty:
            return pd.DataFrame(columns=[year_col, "metric_value", "n_used"])
        raw_w = 1.0 / df["effort"].to_numpy(dtype=np.float64)
        if 0.0 < effort_cap_quantile < 1.0 and len(raw_w) > 1:
            cap = float(np.quantile(raw_w, effort_cap_quantile))
            raw_w = np.minimum(raw_w, cap)
        df["_w"] = raw_w
    else:
        raise ValueError(f"Unknown method: {method}. Expected 'M0', 'M1', or 'M2'.")

    rows = []
    for yr, grp in df.groupby(year_col, observed=True):
        val = agg_fn(grp[value_col].to_numpy(dtype=np.float64), grp["_w"].to_numpy(dtype=np.float64))
        rows.append((int(yr), val, int(len(grp))))

    out = pd.DataFrame(rows, columns=[year_col, "metric_value", "n_used"]).sort_values(year_col)
    return out.reset_index(drop=True)


def estimate_trend_with_cluster_bootstrap(
    obs_df: pd.DataFrame,
    effort_df: pd.DataFrame | None,
    method: str,
    value_col: str,
    cluster_col: str = "haul_id",
    stat: str = "mean",
    effort_cap_quantile: float = 0.95,
    common_cells: pd.DataFrame | None = None,
    n_bootstrap: int = 200,
    seed: int = 42,
    grid_lat_col: str = "grid_lat",
    grid_lon_col: str = "grid_lon",
    year_col: str = "year",
) -> TrendEstimate:
    """Estimate decade trend (OLS + Theil-Sen) and Cluster Bootstrap 95% CI."""
    clean = obs_df.dropna(subset=[year_col, grid_lat_col, grid_lon_col, value_col]).copy()
    if clean.empty:
        return TrendEstimate(np.nan, np.nan, np.nan, np.nan, np.nan, 0, 0, 0)

    series = compute_annual_series(
        clean,
        effort_df=effort_df,
        method=method,
        value_col=value_col,
        stat=stat,
        effort_cap_quantile=effort_cap_quantile,
        common_cells=common_cells,
        grid_lat_col=grid_lat_col,
        grid_lon_col=grid_lon_col,
        year_col=year_col,
    )
    slope_ols, pval_ols, slope_ts = fit_decade_slopes(
        series[year_col].to_numpy(), series["metric_value"].to_numpy()
    )

    if cluster_col not in clean.columns:
        cluster_col = year_col

    # Pre-split indices by cluster for fast vectorized cluster resampling
    grouped_indices = [idx.to_numpy() for _, idx in clean.groupby(cluster_col, sort=False).groups.items()]
    n_clusters = len(grouped_indices)

    if n_bootstrap <= 0 or n_clusters < 3 or not np.isfinite(slope_ols):
        return TrendEstimate(
            slope_ols_per_decade=slope_ols,
            pvalue_ols=pval_ols,
            slope_theilsen_per_decade=slope_ts,
            ci95_low=float("nan"),
            ci95_high=float("nan"),
            n_years=int(len(series)),
            n_records=int(len(clean)),
            n_clusters=n_clusters,
        )

    # Pre-merge effort & common cells once so bootstrap draws don't repeat expensive joins
    work = clean
    if method == "M1" and common_cells is not None and not common_cells.empty:
        restricted = work.merge(common_cells, on=[grid_lat_col, grid_lon_col], how="inner")
        if restricted[year_col].nunique() >= 3:
            work = restricted
            grouped_indices = [
                idx.to_numpy() for _, idx in work.groupby(cluster_col, sort=False).groups.items()
            ]
            n_clusters = len(grouped_indices)
    elif method == "M2":
        if effort_df is None:
            raise ValueError("M2 requires effort_df.")
        work = work.merge(
            effort_df[[grid_lat_col, grid_lon_col, year_col, "effort"]],
            on=[grid_lat_col, grid_lon_col, year_col],
            how="inner",
        )
        work = work.loc[work["effort"] > 0].copy()
        if work.empty:
            return TrendEstimate(slope_ols, pval_ols, slope_ts, np.nan, np.nan, int(len(series)), 0, 0)
        raw_w = 1.0 / work["effort"].to_numpy(dtype=np.float64)
        if 0.0 < effort_cap_quantile < 1.0 and len(raw_w) > 1:
            raw_w = np.minimum(raw_w, float(np.quantile(raw_w, effort_cap_quantile)))
        work["_w"] = raw_w
        grouped_indices = [
            idx.to_numpy() for _, idx in work.groupby(cluster_col, sort=False).groups.items()
        ]
        n_clusters = len(grouped_indices)
    else:
        work = work.copy()
        work["_w"] = 1.0

    work = work.reset_index(drop=True)
    grouped_pos = [pos.to_numpy() for _, pos in work.groupby(cluster_col, sort=False).groups.items()]
    n_clusters = len(grouped_pos)
    unit_clusters = (n_clusters == len(work))

    years_arr = work[year_col].to_numpy(dtype=np.int32)
    uniq_years, year_idx_arr = np.unique(years_arr, return_inverse=True)
    n_uniq_years = len(uniq_years)
    uniq_years_f = uniq_years.astype(np.float64)

    vals_arr = work[value_col].to_numpy(dtype=np.float64)
    w_arr = work["_w"].to_numpy(dtype=np.float64) if "_w" in work.columns else np.ones(len(work))

    # Pre-encode (year, grid_lat, grid_lon) -> integer cell_yr_id for ultra-fast M1 bootstrap
    if method == "M1":
        cell_keys = pd.MultiIndex.from_arrays(
            [years_arr, work[grid_lat_col].to_numpy(), work[grid_lon_col].to_numpy()]
        )
        cell_yr_id, uniq_cells = pd.factorize(cell_keys, sort=False)
        n_cell_yrs = len(uniq_cells)
        cell_yr_yidx = np.searchsorted(uniq_years, np.array([c[0] for c in uniq_cells], dtype=np.int32))
    else:
        cell_yr_id = None
        n_cell_yrs = 0
        cell_yr_yidx = None

    rng = np.random.default_rng(seed)
    boot_slopes = np.empty(n_bootstrap, dtype=np.float64)
    boot_slopes.fill(np.nan)

    for b in range(n_bootstrap):
        sampled_clusters = rng.integers(0, n_clusters, size=n_clusters)
        if unit_clusters:
            sel = sampled_clusters
        else:
            sel = np.concatenate([grouped_pos[c] for c in sampled_clusters])

        b_val = vals_arr[sel]

        if method == "M1":
            b_cid = cell_yr_id[sel]
            cnt = np.bincount(b_cid, minlength=n_cell_yrs)
            present = cnt > 0
            if stat == "mean":
                cell_vals = np.bincount(b_cid, weights=b_val, minlength=n_cell_yrs)[present] / cnt[present]
                p_yidx = cell_yr_yidx[present]
                y_cnt = np.bincount(p_yidx, minlength=n_uniq_years)
                y_valid = y_cnt > 0
                bx = uniq_years_f[y_valid]
                by = np.bincount(p_yidx, weights=cell_vals, minlength=n_uniq_years)[y_valid] / y_cnt[y_valid]
            else:
                # For median: aggregate to present cell-year means/medians then annual median
                cell_vals = np.bincount(b_cid, weights=b_val, minlength=n_cell_yrs)[present] / cnt[present]
                p_yidx = cell_yr_yidx[present]
                bx_list = []
                by_list = []
                for yi in range(n_uniq_years):
                    m = p_yidx == yi
                    if np.any(m):
                        bx_list.append(uniq_years_f[yi])
                        by_list.append(float(np.median(cell_vals[m])))
                bx = np.asarray(bx_list, dtype=np.float64)
                by = np.asarray(by_list, dtype=np.float64)
        else:
            b_yidx = year_idx_arr[sel]
            b_w = w_arr[sel]
            if stat == "mean":
                w_sum = np.bincount(b_yidx, weights=b_w, minlength=n_uniq_years)
                y_valid = w_sum > 0
                bx = uniq_years_f[y_valid]
                by = np.bincount(b_yidx, weights=b_val * b_w, minlength=n_uniq_years)[y_valid] / w_sum[y_valid]
            else:
                bx_list = []
                by_list = []
                for yi in range(n_uniq_years):
                    m = b_yidx == yi
                    if np.any(m):
                        bx_list.append(uniq_years_f[yi])
                        by_list.append(weighted_median(b_val[m], b_w[m]))
                bx = np.asarray(bx_list, dtype=np.float64)
                by = np.asarray(by_list, dtype=np.float64)

        if len(bx) >= 3 and np.ptp(bx) > 0:
            x_c = bx - bx.mean()
            denom = float(np.dot(x_c, x_c))
            if denom > 0:
                boot_slopes[b] = float(np.dot(x_c, by - by.mean()) / denom) * 10.0

    valid_boot = boot_slopes[np.isfinite(boot_slopes)]
    if len(valid_boot) >= 10:
        ci_low, ci_high = np.quantile(valid_boot, [0.025, 0.975])
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return TrendEstimate(
        slope_ols_per_decade=slope_ols,
        pvalue_ols=pval_ols,
        slope_theilsen_per_decade=slope_ts,
        ci95_low=float(ci_low),
        ci95_high=float(ci_high),
        n_years=int(len(series)),
        n_records=int(len(clean)),
        n_clusters=n_clusters,
    )


def compute_fixed_baseline_thermal_trend(
    obs_df: pd.DataFrame,
    temp_grid_df: pd.DataFrame,
    baseline_years: int = 5,
    grid_lat_col: str = "grid_lat",
    grid_lon_col: str = "grid_lon",
    year_col: str = "year",
    temp_col: str = "thetao_mean",
) -> dict:
    """Compute fixed-footprint warming trend (RQ3) on the species' initial baseline cells."""
    if obs_df.empty or temp_grid_df.empty:
        return {
            "fixed_slope_ols_per_decade": float("nan"),
            "fixed_pvalue_ols": float("nan"),
            "n_baseline_cells": 0,
            "n_years": 0,
        }

    min_year = int(obs_df[year_col].min())
    baseline_cells = (
        obs_df.loc[obs_df[year_col] < min_year + baseline_years, [grid_lat_col, grid_lon_col]]
        .drop_duplicates()
    )
    if baseline_cells.empty:
        return {
            "fixed_slope_ols_per_decade": float("nan"),
            "fixed_pvalue_ols": float("nan"),
            "n_baseline_cells": 0,
            "n_years": 0,
        }

    fixed_series = (
        temp_grid_df.merge(baseline_cells, on=[grid_lat_col, grid_lon_col], how="inner")
        .groupby(year_col, observed=True)[temp_col]
        .mean()
        .reset_index()
        .sort_values(year_col)
    )
    slope, pval, ts_slope = fit_decade_slopes(
        fixed_series[year_col].to_numpy(), fixed_series[temp_col].to_numpy()
    )
    return {
        "fixed_slope_ols_per_decade": slope,
        "fixed_pvalue_ols": pval,
        "fixed_slope_theilsen_per_decade": ts_slope,
        "n_baseline_cells": int(len(baseline_cells)),
        "n_years": int(len(fixed_series)),
    }


def evaluate_validation_metrics(
    est_slopes: np.ndarray,
    true_slopes: np.ndarray,
    ci_low: np.ndarray | None = None,
    ci_high: np.ndarray | None = None,
    zero_tol: float = 1e-9,
) -> dict:
    """Compute Bias, MAE, RMSE, Sign Error Rate, and 95% CI Coverage for V1."""
    est = np.asarray(est_slopes, dtype=np.float64)
    truth = np.asarray(true_slopes, dtype=np.float64)
    mask = np.isfinite(est) & np.isfinite(truth)
    est = est[mask]
    truth = truth[mask]
    n = len(est)
    if n == 0:
        return {
            "n_cases": 0,
            "bias": float("nan"),
            "mae": float("nan"),
            "rmse": float("nan"),
            "sign_error_rate": float("nan"),
            "ci95_coverage": float("nan"),
        }

    err = est - truth
    bias = float(np.mean(err))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    nonzero = np.abs(truth) > zero_tol
    if np.any(nonzero):
        sign_err = float(np.mean(np.sign(est[nonzero]) != np.sign(truth[nonzero])))
    else:
        # For null (truth == 0) scenarios, sign error is undefined; report false-positive CI exclusion
        sign_err = float("nan")

    ci_cov = float("nan")
    if ci_low is not None and ci_high is not None:
        lo = np.asarray(ci_low, dtype=np.float64)[mask]
        hi = np.asarray(ci_high, dtype=np.float64)[mask]
        ci_mask = np.isfinite(lo) & np.isfinite(hi)
        if np.any(ci_mask):
            ci_cov = float(np.mean((lo[ci_mask] <= truth[ci_mask]) & (truth[ci_mask] <= hi[ci_mask])))

    return {
        "n_cases": int(n),
        "bias": bias,
        "mae": mae,
        "rmse": rmse,
        "sign_error_rate": sign_err,
        "ci95_coverage": ci_cov,
    }


def spark_compute_m0_m1_m2_annual(
    obs_sdf,
    target_effort_sdf,
    value_col: str,
    effort_cap_quantile: float = 0.95,
    species_col: str = "aphiaid",
    region_col: str = "region",
    year_col: str = "year",
    grid_lat_col: str = "grid_lat",
    grid_lon_col: str = "grid_lon",
):
    """PySpark DataFrame implementation of M0, M1, and M2 annual weighted means.

    Shared helper for executing identical M0/M1/M2 estimators on global OBIS.
    Returns a DataFrame with columns:
      `[species_col, region_col, year_col, method, metric_value, n_used]`
    """
    from pyspark.sql import functions as F

    base = obs_sdf.filter(
        F.col(value_col).isNotNull()
        & F.col(grid_lat_col).isNotNull()
        & F.col(grid_lon_col).isNotNull()
        & F.col(year_col).isNotNull()
    )

    # M0: Uncorrected baseline (w = 1)
    m0 = (
        base.groupBy(species_col, region_col, year_col)
        .agg(
            F.avg(value_col).alias("metric_value"),
            F.count("*").alias("n_used"),
        )
        .withColumn("method", F.lit("M0"))
    )

    # M1: Unique (grid_lat, grid_lon, year) presence
    m1 = (
        base.groupBy(species_col, region_col, year_col, grid_lat_col, grid_lon_col)
        .agg(F.avg(value_col).alias("cell_val"))
        .groupBy(species_col, region_col, year_col)
        .agg(
            F.avg("cell_val").alias("metric_value"),
            F.count("*").alias("n_used"),
        )
        .withColumn("method", F.lit("M1"))
    )

    # M2: Target-group inverse effort weighting with quantile cap
    joined = base.join(
        target_effort_sdf.filter(F.col("effort") > 0),
        on=[grid_lat_col, grid_lon_col, year_col],
        how="inner",
    ).withColumn("raw_w", F.lit(1.0) / F.col("effort"))

    cap_val = joined.approxQuantile("raw_w", [effort_cap_quantile], 0.001)[0]
    m2 = (
        joined.withColumn("w", F.least(F.col("raw_w"), F.lit(float(cap_val))))
        .groupBy(species_col, region_col, year_col)
        .agg(
            (F.sum(F.col(value_col) * F.col("w")) / F.sum("w")).alias("metric_value"),
            F.count("*").alias("n_used"),
        )
        .withColumn("method", F.lit("M2"))
    )

    cols = [species_col, region_col, year_col, "method", "metric_value", "n_used"]
    return m0.select(cols).unionByName(m1.select(cols)).unionByName(m2.select(cols))
