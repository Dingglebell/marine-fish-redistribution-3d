"""(V1a) - Method validation via controlled sampling degradation on FISHGLOB v2.0.1.

Experimental design:
1. Load clean FISHGLOB v2.0.1 observations and unique hauls (1993-2021) using PySpark.
2. Select long-term standardized surveys (>= 15 years, >= 1,000 hauls with valid lat & depth)
   and well-sampled marine fish species (>= 15 years, >= 200 positive hauls per survey).
3. Compute the Ground-Truth reference trend on the complete standardized survey using
   haul-level occupancy p_{s,g,t} = k_{s,g,t} / H_{g,t} (accounting for true surveyed absences).
4. Apply three controlled sampling-degradation scenarios (hiding absences to mimic OBIS):
   - `lat_time_bias`: sampling probability shifts strongly northward over time.
   - `depth_time_bias`: sampling probability shifts strongly toward deeper waters over time.
   - `combined_bias`: simultaneous latitude + depth sampling drift over time.
5. Run M0, M1, M2 + Cluster Bootstrap 95% CI + BH-FDR on each degraded presence-only dataset
   (M2 estimates target-group effort ONLY from the degraded fish hauls).
6. Output species-level results and aggregated Bias, MAE, RMSE, Sign Error Rate, and 95% CI
   Coverage to data/outputs/.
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
sys.path.insert(0, str(_SCRIPTS_DIR / "2_cleaning"))

from h_methods_core import (
    apply_bh_fdr,
    compute_target_group_effort,
    estimate_trend_with_cluster_bootstrap,
    evaluate_validation_metrics,
    fit_decade_slopes,
    identify_common_grid_cells,
    weighted_mean,
    weighted_median,
)
from h_spark_config import build_spark


def load_fishglob_validation_subset(
    repo_root: Path,
    min_survey_years: int = 15,
    min_survey_hauls: int = 1000,
    min_species_years: int = 15,
    min_species_hauls: int = 200,
    max_species_per_survey: int = 15,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[str, int, str]]]:
    """Use PySpark to filter & extract the V1a validation subset from FISHGLOB v2.0.1."""
    from pyspark.sql import functions as F

    obs_path = repo_root / "data/clean/fishglob/catch.parquet"
    hauls_path = repo_root / "data/clean/fishglob/hauls.parquet"

    spark = build_spark("MRS_V1a_FISHGLOB_Extract")
    try:
        hauls_sdf = (
            spark.read.parquet(str(hauls_path))
            .filter(
                F.col("in_study_period_1993_2024")
                & F.col("lat").isNotNull()
                & F.col("lon").isNotNull()
                & F.col("depth_m").isNotNull()
                & (F.col("depth_m") >= 0.0)
            )
            .select("survey", "haul_id", "year", "lat", "lon", "grid_lat", "grid_lon", "depth_m")
        )

        # Select long-term standardized surveys with good spatial/depth coverage
        survey_stats = (
            hauls_sdf.groupBy("survey")
            .agg(
                F.countDistinct("year").alias("n_years"),
                F.countDistinct("haul_id").alias("n_hauls"),
                (F.max("lat") - F.min("lat")).alias("lat_span"),
                (F.max("depth_m") - F.min("depth_m")).alias("depth_span"),
            )
            .filter(
                (F.col("n_years") >= min_survey_years)
                & (F.col("n_hauls") >= min_survey_hauls)
                & (F.col("lat_span") >= 3.0)
                & (F.col("depth_span") >= 80.0)
            )
            .orderBy(F.desc("n_hauls"))
        )
        selected_surveys = [r["survey"] for r in survey_stats.collect()]

        hauls_sel = hauls_sdf.filter(F.col("survey").isin(selected_surveys))

        obs_sdf = (
            spark.read.parquet(str(obs_path))
            .filter(
                F.col("survey").isin(selected_surveys)
                & F.col("in_study_period_1993_2024")
                & F.col("aphiaid").isNotNull()
                & F.col("has_positive_abundance")
                & F.col("valid_coord")
                & F.col("valid_depth")
            )
            .select(
                "survey",
                "haul_id",
                "year",
                "lat",
                "lon",
                "grid_lat",
                "grid_lon",
                "depth_m",
                "aphiaid",
                "accepted_name",
            )
            .dropDuplicates(["survey", "haul_id", "aphiaid"])
        )

        sp_stats = (
            obs_sdf.groupBy("survey", "aphiaid")
            .agg(
                F.first("accepted_name", ignorenulls=True).alias("accepted_name"),
                F.countDistinct("year").alias("n_years"),
                F.countDistinct("haul_id").alias("n_hauls"),
            )
            .filter(
                (F.col("n_years") >= min_species_years)
                & (F.col("n_hauls") >= min_species_hauls)
            )
            .orderBy("survey", F.desc("n_hauls"))
            .collect()
        )

        selected_pairs: list[tuple[str, int, str]] = []
        per_survey_count: dict[str, int] = {}
        for r in sp_stats:
            s = str(r["survey"])
            if per_survey_count.get(s, 0) < max_species_per_survey:
                selected_pairs.append((s, int(r["aphiaid"]), str(r["accepted_name"] or "")))
                per_survey_count[s] = per_survey_count.get(s, 0) + 1

        hauls_pdf = hauls_sel.toPandas()
        # Keep all fish observations in selected surveys (for target-group effort)
        # Note: deduplicated by (survey, haul_id, aphiaid)
        selected_aphia = sorted({p[1] for p in selected_pairs})
        obs_sel_pdf = obs_sdf.filter(F.col("aphiaid").isin(selected_aphia)).toPandas()
        return hauls_pdf, obs_sel_pdf, selected_pairs
    finally:
        spark.stop()


def compute_survey_ground_truth(
    sp_obs: pd.DataFrame,
    survey_hauls: pd.DataFrame,
) -> dict[str, float]:
    """Compute true occupancy-weighted range centroid trends on the complete standardized survey.

    For each cell-year (grid_lat, grid_lon, year) sampled by the survey:
      p_{g,t} = k_{s,g,t} / H_{g,t}
    where H_{g,t} is the total number of hauls (including true absences!).
    """
    haul_effort = (
        survey_hauls.groupby(["year", "grid_lat", "grid_lon"], observed=True)
        .agg(
            H=("haul_id", "nunique"),
            cell_lat=("lat", "mean"),
            cell_depth=("depth_m", "median"),
        )
        .reset_index()
    )

    sp_counts = (
        sp_obs.groupby(["year", "grid_lat", "grid_lon"], observed=True)
        .agg(
            k=("haul_id", "nunique"),
            sp_lat=("lat", "mean"),
            sp_depth=("depth_m", "median"),
        )
        .reset_index()
    )

    merged = haul_effort.merge(sp_counts, on=["year", "grid_lat", "grid_lon"], how="inner")
    merged["occ"] = merged["k"] / merged["H"]

    years = []
    lat_vals = []
    depth_vals = []
    for yr, grp in merged.groupby("year", observed=True):
        w = grp["occ"].to_numpy(dtype=np.float64)
        years.append(int(yr))
        lat_vals.append(weighted_mean(grp["sp_lat"].to_numpy(dtype=np.float64), w))
        depth_vals.append(weighted_median(grp["sp_depth"].to_numpy(dtype=np.float64), w))

    yr_arr = np.asarray(years, dtype=np.float64)
    lat_ols, lat_p, lat_ts = fit_decade_slopes(yr_arr, np.asarray(lat_vals, dtype=np.float64))
    dep_ols, dep_p, dep_ts = fit_decade_slopes(yr_arr, np.asarray(depth_vals, dtype=np.float64))
    return {
        "truth_lat_ols": lat_ols,
        "truth_lat_ts": lat_ts,
        "truth_depth_ols": dep_ols,
        "truth_depth_ts": dep_ts,
        "truth_n_years": len(years),
    }


def degrade_survey_hauls(
    survey_hauls: pd.DataFrame,
    scenario: str,
    rng: np.random.Generator,
) -> set[str]:
    """Subsample hauls with time-varying spatial or depth sampling bias.

    Returns the set of retained haul_id values.
    """
    yr = survey_hauls["year"].to_numpy(dtype=np.float64)
    t_norm = (yr - yr.min()) / max(1.0, (yr.max() - yr.min()))  # 0 (early) -> 1 (late)

    lat = survey_hauls["lat"].to_numpy(dtype=np.float64)
    lat_q10, lat_q90 = np.quantile(lat, [0.10, 0.90])
    lat_norm = np.clip((lat - lat_q10) / max(1e-6, lat_q90 - lat_q10), 0.0, 1.0)

    dep = survey_hauls["depth_m"].to_numpy(dtype=np.float64)
    dep_q10, dep_q90 = np.quantile(dep, [0.10, 0.90])
    dep_norm = np.clip((dep - dep_q10) / max(1e-6, dep_q90 - dep_q10), 0.0, 1.0)

    if scenario == "lat_time_bias":
        # Early: southern hauls kept at 0.85, northern at 0.12; reverses in late years
        score = (1.0 - t_norm) * (1.0 - lat_norm) + t_norm * lat_norm
        p_keep = 0.12 + 0.78 * score
    elif scenario == "depth_time_bias":
        # Early: shallow hauls kept at 0.85, deep at 0.12; reverses in late years
        score = (1.0 - t_norm) * (1.0 - dep_norm) + t_norm * dep_norm
        p_keep = 0.12 + 0.78 * score
    elif scenario == "combined_bias":
        # Both latitude (northward) and depth (deeper) drift over time
        s_lat = (1.0 - t_norm) * (1.0 - lat_norm) + t_norm * lat_norm
        s_dep = (1.0 - t_norm) * (1.0 - dep_norm) + t_norm * dep_norm
        p_keep = 0.10 + 0.82 * (0.5 * s_lat + 0.5 * s_dep)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    keep_mask = rng.random(len(survey_hauls)) < p_keep
    return set(survey_hauls.loc[keep_mask, "haul_id"].tolist())


def run_v1a_fishglob(
    repo_root: Path,
    n_bootstrap: int = 120,
    seed: int = 2026,
    max_species_per_survey: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hauls_pdf, obs_pdf, selected_pairs = load_fishglob_validation_subset(
        repo_root,
        max_species_per_survey=max_species_per_survey,
    )
    print(
        f"Loaded V1a subset: {hauls_pdf['survey'].nunique()} surveys, "
        f"{len(hauls_pdf):,} hauls, {len(selected_pairs)} species-survey pairs."
    )

    scenarios = ["lat_time_bias", "depth_time_bias", "combined_bias"]
    rng = np.random.default_rng(seed)

    # Pre-split by survey for speed
    hauls_by_survey = {s: g.copy() for s, g in hauls_pdf.groupby("survey", sort=False)}
    obs_by_survey = {s: g.copy() for s, g in obs_pdf.groupby("survey", sort=False)}

    # Pre-compute ground truth for each (survey, aphiaid)
    truth_map: dict[tuple[str, int], dict[str, float]] = {}
    for survey, aphiaid, _ in selected_pairs:
        s_obs = obs_by_survey[survey]
        sp_obs = s_obs.loc[s_obs["aphiaid"] == aphiaid]
        truth_map[(survey, aphiaid)] = compute_survey_ground_truth(sp_obs, hauls_by_survey[survey])

    records = []
    for sc_idx, scenario in enumerate(scenarios):
        print(f"Running V1a scenario [{sc_idx + 1}/{len(scenarios)}]: {scenario}")
        # Degrade each survey once per scenario so all species share the same target-group effort
        degraded_obs_by_survey: dict[str, pd.DataFrame] = {}
        effort_by_survey: dict[str, pd.DataFrame] = {}
        common_by_survey: dict[str, pd.DataFrame] = {}

        for survey, s_hauls in hauls_by_survey.items():
            if survey not in obs_by_survey:
                continue
            kept_hauls = degrade_survey_hauls(s_hauls, scenario, rng)
            s_obs = obs_by_survey[survey]
            deg_obs = s_obs.loc[s_obs["haul_id"].isin(kept_hauls)].copy()
            degraded_obs_by_survey[survey] = deg_obs
            # Target-group effort computed ONLY from degraded presence-only fish records
            eff = compute_target_group_effort(deg_obs, event_col="haul_id")
            effort_by_survey[survey] = eff
            common_by_survey[survey] = identify_common_grid_cells(eff)

        for pair_idx, (survey, aphiaid, accepted_name) in enumerate(selected_pairs):
            deg_obs = degraded_obs_by_survey[survey]
            sp_deg = deg_obs.loc[deg_obs["aphiaid"] == aphiaid]
            if len(sp_deg) < 30 or sp_deg["year"].nunique() < 8:
                continue

            eff = effort_by_survey[survey]
            common = common_by_survey[survey]
            truth = truth_map[(survey, aphiaid)]

            for metric_name, val_col, stat, truth_ols, truth_ts in [
                ("latitude_deg", "lat", "mean", truth["truth_lat_ols"], truth["truth_lat_ts"]),
                ("depth_m", "depth_m", "median", truth["truth_depth_ols"], truth["truth_depth_ts"]),
            ]:
                for method in ("M0", "M1", "M2"):
                    est = estimate_trend_with_cluster_bootstrap(
                        sp_deg,
                        effort_df=eff,
                        method=method,
                        value_col=val_col,
                        cluster_col="haul_id",
                        stat=stat,
                        effort_cap_quantile=0.95,
                        common_cells=common,
                        n_bootstrap=n_bootstrap,
                        seed=seed + sc_idx * 10000 + pair_idx * 10 + (0 if metric_name == "latitude_deg" else 5),
                    )
                    records.append(
                        {
                            "scenario": scenario,
                            "survey": survey,
                            "aphiaid": aphiaid,
                            "accepted_name": accepted_name,
                            "metric": metric_name,
                            "method": method,
                            "truth_ols_per_decade": truth_ols,
                            "truth_ts_per_decade": truth_ts,
                            "est_ols_per_decade": est.slope_ols_per_decade,
                            "est_ts_per_decade": est.slope_theilsen_per_decade,
                            "pvalue_ols": est.pvalue_ols,
                            "ci95_low": est.ci95_low,
                            "ci95_high": est.ci95_high,
                            "n_years": est.n_years,
                            "n_records": est.n_records,
                            "n_clusters": est.n_clusters,
                        }
                    )

    res_df = pd.DataFrame(records)
    # Apply Benjamini-Hochberg FDR within each (scenario, metric, method)
    res_df["qvalue_bh"] = np.nan
    for _, grp_idx in res_df.groupby(["scenario", "metric", "method"]).groups.items():
        res_df.loc[grp_idx, "qvalue_bh"] = apply_bh_fdr(res_df.loc[grp_idx, "pvalue_ols"])

    # Aggregate validation metrics
    summary_rows = []
    for (scenario, metric, method), grp in res_df.groupby(["scenario", "metric", "method"]):
        m = evaluate_validation_metrics(
            est_slopes=grp["est_ols_per_decade"].to_numpy(),
            true_slopes=grp["truth_ols_per_decade"].to_numpy(),
            ci_low=grp["ci95_low"].to_numpy(),
            ci_high=grp["ci95_high"].to_numpy(),
            zero_tol=1e-6,
        )
        m_ts = evaluate_validation_metrics(
            est_slopes=grp["est_ts_per_decade"].to_numpy(),
            true_slopes=grp["truth_ts_per_decade"].to_numpy(),
            zero_tol=1e-6,
        )
        summary_rows.append(
            {
                "scenario": scenario,
                "metric": metric,
                "method": method,
                "n_cases": m["n_cases"],
                "bias_ols": m["bias"],
                "mae_ols": m["mae"],
                "rmse_ols": m["rmse"],
                "sign_error_rate_ols": m["sign_error_rate"],
                "ci95_coverage": m["ci95_coverage"],
                "bias_theilsen": m_ts["bias"],
                "rmse_theilsen": m_ts["rmse"],
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(["scenario", "metric", "method"]).reset_index(drop=True)

    out_dir = repo_root / "data/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_dir / "v1a_fishglob_species_results.csv", index=False)
    summary_df.to_csv(out_dir / "v1a_fishglob_summary.csv", index=False)

    meta = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "V1a_FISHGLOB_controlled_degradation",
        "fishglob_version": "v2.0.1",
        "n_surveys": int(hauls_pdf["survey"].nunique()),
        "surveys": sorted(hauls_pdf["survey"].unique().tolist()),
        "n_species_survey_pairs": len(selected_pairs),
        "scenarios": scenarios,
        "n_bootstrap": n_bootstrap,
        "effort_cap_quantile": 0.95,
        "seed": seed,
    }
    (out_dir / "v1a_fishglob_run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return res_df, summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V1a FISHGLOB controlled degradation validation.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--n-bootstrap", type=int, default=120)
    parser.add_argument("--max-species-per-survey", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    _, summary_df = run_v1a_fishglob(
        args.repo_root,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        max_species_per_survey=args.max_species_per_survey,
    )
    print("\n=== V1a FISHGLOB Controlled Degradation Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
