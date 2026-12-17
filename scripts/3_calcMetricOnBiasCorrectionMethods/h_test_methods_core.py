"""Unit tests for core distribution and bias-correction methods (M0, M1, M2, weighted stats, bootstrap CI, FDR)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h_methods_core import (
    apply_bh_fdr,
    compute_annual_series,
    compute_fixed_baseline_thermal_trend,
    compute_target_group_effort,
    estimate_trend_with_cluster_bootstrap,
    evaluate_validation_metrics,
    identify_common_grid_cells,
    weighted_mean,
    weighted_median,
)


def test_weighted_mean_and_median():
    v = np.array([10.0, 20.0, 100.0])
    w = np.array([1.0, 1.0, 8.0])
    assert pytest.approx(weighted_mean(v, w), rel=1e-6) == (10 + 20 + 800) / 10.0
    assert weighted_median(v, w) == 100.0


def test_m2_corrects_spatiotemporal_effort_bias():
    """When true occupancy is uniform across latitudes 40..50 with 0 trend,
    increasing sampling effort in northern cells over time biases M0 northward,
    while M2 (inverse target-group effort) recovers ~0 slope."""
    rng = np.random.default_rng(123)
    rows = []
    effort_rows = []
    for year in range(1995, 2020):
        t = (year - 1995) / 24.0
        for lat in np.arange(40.0, 50.5, 1.0):
            # Sampling effort shifts strongly northward over time
            north_frac = (lat - 40.0) / 10.0
            n_hauls = int(round(5 + 45 * ((1 - t) * (1 - north_frac) + t * north_frac)))
            effort_rows.append({"grid_lat": lat, "grid_lon": 0.0, "year": year, "effort": float(n_hauls)})
            # True species occupancy is constant = 0.4 everywhere, zero range shift
            k_pres = rng.binomial(n_hauls, 0.4)
            for k in range(k_pres):
                rows.append(
                    {
                        "year": year,
                        "grid_lat": lat,
                        "grid_lon": 0.0,
                        "lat": lat,
                        "haul_id": f"{year}_{lat}_{k}",
                    }
                )

    obs_df = pd.DataFrame(rows)
    effort_df = pd.DataFrame(effort_rows)
    common = identify_common_grid_cells(effort_df)

    res_m0 = estimate_trend_with_cluster_bootstrap(obs_df, effort_df, "M0", "lat", n_bootstrap=50, seed=1)
    res_m1 = estimate_trend_with_cluster_bootstrap(
        obs_df, effort_df, "M1", "lat", common_cells=common, n_bootstrap=50, seed=1
    )
    res_m2 = estimate_trend_with_cluster_bootstrap(obs_df, effort_df, "M2", "lat", n_bootstrap=50, seed=1)

    # M0 should be strongly biased positive (> 0.8 deg/decade); M1 & M2 should be close to 0
    assert res_m0.slope_ols_per_decade > 0.8
    assert abs(res_m1.slope_ols_per_decade) < 0.35
    assert abs(res_m2.slope_ols_per_decade) < 0.35


def test_fixed_baseline_thermal_trend():
    obs = pd.DataFrame({"year": [1995, 1996, 2005], "grid_lat": [50.0, 50.0, 55.0], "grid_lon": [2.0, 2.0, 2.0]})
    grid = pd.DataFrame(
        {
            "year": np.arange(1995, 2015),
            "grid_lat": 50.0,
            "grid_lon": 2.0,
            "thetao_mean": 10.0 + 0.05 * (np.arange(1995, 2015) - 1995),  # +0.5 C / decade
        }
    )
    res = compute_fixed_baseline_thermal_trend(obs, grid, baseline_years=5)
    assert pytest.approx(res["fixed_slope_ols_per_decade"], rel=1e-4) == 0.5
    assert res["n_baseline_cells"] == 1


def test_bh_fdr_and_validation_metrics():
    q = apply_bh_fdr([0.001, 0.04, np.nan, 0.5])
    assert q[0] < 0.01
    assert np.isnan(q[2])
    m = evaluate_validation_metrics(
        est_slopes=np.array([1.1, -0.9, 0.2]),
        true_slopes=np.array([1.0, -1.0, -0.5]),
        ci_low=np.array([0.8, -1.2, -0.1]),
        ci_high=np.array([1.3, -0.7, 0.5]),
    )
    assert m["n_cases"] == 3
    assert pytest.approx(m["sign_error_rate"], rel=1e-6) == 1.0 / 3.0
    assert pytest.approx(m["ci95_coverage"], rel=1e-6) == 2.0 / 3.0
