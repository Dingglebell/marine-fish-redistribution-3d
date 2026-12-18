"""(V1b) - Method validation on known-trend synthetic simulations.

Experimental design:
- Simulates 30-year (1995-2024) marine fish presence datasets on a 32-cell 1.0-deg grid with
  EXACT known ground-truth trends:
  1. `null_zero`:      0.0 deg/decade latitude,   0.0 m/decade depth
  2. `poleward_deep`: +0.6 deg/decade latitude, +15.0 m/decade depth
  3. `equator_shoal`: -0.6 deg/decade latitude, -15.0 m/decade depth
- Applies time-increasing sampling effort bias (effort shifts northward & deeper over time,
  testing `moderate_bias` and `strong_bias` regimes) across N_rep independent Monte Carlo
  replicates per regime.
- Runs M0, M1, M2 + Cluster Bootstrap 95% CI (clustered by survey event) and computes:
  Bias, MAE, RMSE, Sign Error Rate (and False-Positive Rate for null), and 95% CI Coverage.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SCRIPTS_DIR / "3_calcMetricOnBiasCorrectionMethods"))

from h_methods_core import (
    estimate_trend_with_cluster_bootstrap,
    evaluate_validation_metrics,
    identify_common_grid_cells,
    weighted_mean,
    weighted_median,
)

TREND_REGIMES = {
    "null_zero": {"lat_slope_dec": 0.0, "depth_slope_dec": 0.0},
    "poleward_deep": {"lat_slope_dec": 0.6, "depth_slope_dec": 15.0},
    "equator_shoal": {"lat_slope_dec": -0.6, "depth_slope_dec": -15.0},
}

BIAS_STRENGTHS = {
    "moderate_bias": 1.4,
    "strong_bias": 2.4,
}


def simulate_one_replicate(
    true_lat_slope_dec: float,
    true_depth_slope_dec: float,
    bias_strength: float,
    rng: np.random.Generator,
    start_year: int = 1995,
    end_year: int = 2024,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Generate one synthetic 30-year dataset with known range shift and time-varying effort."""
    years = np.arange(start_year, end_year + 1)
    t_centered = (years - years.mean()) / 10.0  # decades centered at 0

    # Spatial grid: 16 latitude bands (40.0 to 55.0 step 1.0) x 2 longitudes = 32 cells
    lat_cells = np.arange(40.0, 56.0, 1.0)
    lon_cells = np.array([2.0, 3.0])
    grid_lat_all, grid_lon_all = np.meshgrid(lat_cells, lon_cells, indexing="ij")
    grid_lat_all = grid_lat_all.ravel()
    grid_lon_all = grid_lon_all.ravel()
    n_cells = len(grid_lat_all)

    # Cell-specific bathymetry gradient (correlated weakly with latitude, spanning 40..320m)
    cell_base_depth = 80.0 + 180.0 * ((grid_lat_all - 40.0) / 15.0) + rng.normal(0, 15.0, n_cells)
    cell_base_depth = np.clip(cell_base_depth, 30.0, 350.0)

    # True species niche parameters
    lat_center_0 = 47.5
    lat_sigma = 3.5
    depth_center_0 = 160.0
    depth_sigma = 45.0

    obs_rows = []
    effort_rows = []
    true_ann_lat = []
    true_ann_depth = []

    for yi, yr in enumerate(years):
        t_dec = t_centered[yi]
        t_norm = (yr - start_year) / max(1, (end_year - start_year))  # 0..1

        # True occupancy probability per cell (Gaussian niche shifting linearly in lat)
        mu_lat = lat_center_0 + true_lat_slope_dec * t_dec
        mu_dep = depth_center_0 + true_depth_slope_dec * t_dec
        occ_prob = 0.55 * np.exp(-0.5 * ((grid_lat_all - mu_lat) / lat_sigma) ** 2)
        occ_prob = np.clip(occ_prob, 0.02, 0.85)

        # Exact population-level centroid on the fixed complete grid
        true_ann_lat.append(weighted_mean(grid_lat_all, occ_prob))
        true_ann_depth.append(mu_dep)

        # Time-increasing sampling bias: effort shifts northward over time
        lat_norm = (grid_lat_all - 40.0) / 15.0  # 0 (south) -> 1 (north)
        log_effort = bias_strength * (t_norm - 0.5) * (2.0 * lat_norm - 1.0)
        mean_hauls = np.clip(12.0 * np.exp(log_effort), 2.0, 80.0)
        n_hauls_vec = np.maximum(1, rng.poisson(mean_hauls))

        for ci in range(n_cells):
            h = int(n_hauls_vec[ci])
            glat = float(grid_lat_all[ci])
            glon = float(grid_lon_all[ci])
            effort_rows.append({"grid_lat": glat, "grid_lon": glon, "year": int(yr), "effort": float(h)})

            k_pres = int(rng.binomial(h, occ_prob[ci]))
            if k_pres > 0:
                # Sampled depth reflects species' shifting preferred depth + slight cell bathymetry pull
                # Plus time-varying depth sampling bias (deeper hauls sampled more in later years)
                depth_bias_shift = 12.0 * bias_strength * (t_norm - 0.5) * (lat_norm[ci] - 0.5)
                sampled_depths = np.clip(
                    rng.normal(mu_dep + 0.15 * (cell_base_depth[ci] - 160.0) + depth_bias_shift, 22.0, k_pres),
                    5.0,
                    600.0,
                )
                sampled_lats = glat + rng.normal(0.0, 0.08, k_pres)
                for k in range(k_pres):
                    obs_rows.append(
                        {
                            "year": int(yr),
                            "grid_lat": glat,
                            "grid_lon": glon,
                            "lat": float(sampled_lats[k]),
                            "depth_m": float(sampled_depths[k]),
                            "haul_id": f"{yr}_{ci}_{k}",
                        }
                    )

    # Exact realized ground-truth slope on the complete grid (accounts for boundary truncation)
    x_c = years - years.mean()
    realized_true_lat_slope = float(np.dot(x_c, np.asarray(true_ann_lat) - np.mean(true_ann_lat)) / np.dot(x_c, x_c)) * 10.0
    realized_true_depth_slope = float(true_depth_slope_dec)

    return (
        pd.DataFrame(obs_rows),
        pd.DataFrame(effort_rows),
        realized_true_lat_slope,
        realized_true_depth_slope,
    )


def run_v1b_simulation(
    repo_root: Path,
    n_replicates: int = 50,
    n_bootstrap: int = 100,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []

    total_runs = len(TREND_REGIMES) * len(BIAS_STRENGTHS) * n_replicates
    done = 0
    for bias_name, bias_val in BIAS_STRENGTHS.items():
        for regime_name, rcfg in TREND_REGIMES.items():
            print(f"Simulating V1b: {bias_name} x {regime_name} ({n_replicates} reps)...")
            for rep in range(n_replicates):
                obs_df, eff_df, true_lat, true_dep = simulate_one_replicate(
                    true_lat_slope_dec=rcfg["lat_slope_dec"],
                    true_depth_slope_dec=rcfg["depth_slope_dec"],
                    bias_strength=bias_val,
                    rng=rng,
                )
                common = identify_common_grid_cells(eff_df)

                for metric_name, val_col, stat, truth_val in [
                    ("latitude_deg", "lat", "mean", true_lat),
                    ("depth_m", "depth_m", "median", true_dep),
                ]:
                    for method in ("M0", "M1", "M2"):
                        est = estimate_trend_with_cluster_bootstrap(
                            obs_df,
                            effort_df=eff_df,
                            method=method,
                            value_col=val_col,
                            cluster_col="haul_id",
                            stat=stat,
                            effort_cap_quantile=0.95,
                            common_cells=common,
                            n_bootstrap=n_bootstrap,
                            seed=seed + done * 10 + (0 if metric_name == "latitude_deg" else 5),
                        )
                        rows.append(
                            {
                                "bias_regime": bias_name,
                                "trend_regime": regime_name,
                                "replicate": rep,
                                "metric": metric_name,
                                "method": method,
                                "truth_per_decade": truth_val,
                                "est_ols_per_decade": est.slope_ols_per_decade,
                                "est_ts_per_decade": est.slope_theilsen_per_decade,
                                "pvalue_ols": est.pvalue_ols,
                                "ci95_low": est.ci95_low,
                                "ci95_high": est.ci95_high,
                                "n_years": est.n_years,
                                "n_records": est.n_records,
                            }
                        )
                done += 1

    rep_df = pd.DataFrame(rows)

    summary_rows = []
    for (bias_name, regime_name, metric, method), grp in rep_df.groupby(
        ["bias_regime", "trend_regime", "metric", "method"]
    ):
        m = evaluate_validation_metrics(
            est_slopes=grp["est_ols_per_decade"].to_numpy(),
            true_slopes=grp["truth_per_decade"].to_numpy(),
            ci_low=grp["ci95_low"].to_numpy(),
            ci_high=grp["ci95_high"].to_numpy(),
            zero_tol=1e-6,
        )
        # For null_zero, false positive rate = 1 - CI95 coverage (CI excludes 0)
        fpr = float(1.0 - m["ci95_coverage"]) if regime_name == "null_zero" else float("nan")
        summary_rows.append(
            {
                "bias_regime": bias_name,
                "trend_regime": regime_name,
                "metric": metric,
                "method": method,
                "n_replicates": m["n_cases"],
                "bias": m["bias"],
                "mae": m["mae"],
                "rmse": m["rmse"],
                "sign_error_rate": m["sign_error_rate"],
                "false_positive_rate_null": fpr,
                "ci95_coverage": m["ci95_coverage"],
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["bias_regime", "trend_regime", "metric", "method"])
        .reset_index(drop=True)
    )

    out_dir = repo_root / "data/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_df.to_csv(out_dir / "v1b_simulation_replicates.csv", index=False)
    summary_df.to_csv(out_dir / "v1b_simulation_summary.csv", index=False)

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "V1b_known_trend_simulation",
        "trend_regimes": TREND_REGIMES,
        "bias_strengths": BIAS_STRENGTHS,
        "n_replicates_per_cell": n_replicates,
        "n_bootstrap": n_bootstrap,
        "effort_cap_quantile": 0.95,
        "seed": seed,
    }
    (out_dir / "v1b_simulation_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rep_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V1b known-trend simulation validation.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--n-replicates", type=int, default=40)
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    _, summary_df = run_v1b_simulation(
        args.repo_root,
        n_replicates=args.n_replicates,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print("\n=== V1b Known-Trend Simulation Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
