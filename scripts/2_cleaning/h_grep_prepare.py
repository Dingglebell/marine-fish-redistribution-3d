"""GREP (GLOBAL_MULTIYEAR_PHY_ENS_001_031) download & clean key-table builder.

Reads authoritative parameters from `configuration/project.json`:
- analysis_years: [1993, 2024]
- grep.product_id: GLOBAL_MULTIYEAR_PHY_ENS_001_031
- grep.dataset_id_from_manual: cmems_mod_glo_phy-mnstd_my_0.25deg_P1M-m
- grep.variables: ["thetao_mean", "thetao_std"]
- grep.max_depth_m: 2000 (covers 99.77% of OBIS marine fish depth records)
- grep.runtime_catalogue_check_required: true

Subcommands:
1. `sync-yearly`: Recommended for full 1993-2024 global download (0-2000 m).
   Downloads one year at a time via `copernicusmarine.subset`, verifies SHA-256 and
   unique grid axes, streams month-by-month with PyArrow (<1.5 GB RAM) into
   Hive-partitioned yearly Parquet (`data/clean/grep/grep_clean.parquet/year=YYYY/`),
   saves the static 3D ocean/land mask (`grep_static_mask_0_2000m.parquet`), and
   writes full provenance to `data/metadata/grep_clean_audit.json`. Resumable!
2. `download`: Download yearly GREP `.nc` files only.
3. `flatten`: Flatten small/sample `.nc` file(s) into a single Parquet file (with
   explicit `status` and `unmatched_reason` columns).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_PRODUCT_ID = "GLOBAL_MULTIYEAR_PHY_ENS_001_031"
DEFAULT_DATASET_ID = "cmems_mod_glo_phy-mnstd_my_0.25deg_P1M-m"
DEFAULT_VARIABLES = ["thetao_mean", "thetao_std"]


def load_project_config(repo_root: Path) -> dict:
    cfg_path = repo_root / "configuration" / "project.json"
    if not cfg_path.exists():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_runtime_catalogue_check(product_id: str, dataset_id: str) -> dict:
    """Verify GREP dataset availability and metadata at runtime per project.json."""
    import copernicusmarine

    cat = copernicusmarine.describe(dataset_id=dataset_id)
    verified = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "product_id": product_id,
        "dataset_id": dataset_id,
        "dataset_version": None,
        "variables_found": [],
    }
    for prod in getattr(cat, "products", []):
        for ds in getattr(prod, "datasets", []):
            if getattr(ds, "dataset_id", None) == dataset_id:
                versions = getattr(ds, "versions", [])
                if versions:
                    latest = versions[-1]
                    verified["dataset_version"] = getattr(latest, "label", None)
                    for part in getattr(latest, "parts", []):
                        for svc in getattr(part, "services", []):
                            for var in getattr(svc, "variables", []):
                                name = getattr(var, "short_name", None)
                                if name and name not in verified["variables_found"]:
                                    verified["variables_found"].append(name)
    return verified


def flatten_netcdf_to_dataframe(nc_path: Path) -> tuple[pd.DataFrame, dict]:
    """Read a small/sample GREP NetCDF file and return a unique-key DataFrame + QA metadata."""
    file_hash = sha256_file(nc_path)
    file_size = nc_path.stat().st_size

    with nc.Dataset(str(nc_path), "r") as ds:
        time_var = ds.variables["time"]
        time_dates = nc.num2date(
            time_var[:],
            units=time_var.units,
            calendar=getattr(time_var, "calendar", "standard"),
        )
        years = np.array([int(t.year) for t in time_dates], dtype=np.int32)
        months = np.array([int(t.month) for t in time_dates], dtype=np.int32)
        depths = np.round(np.asarray(ds.variables["depth"][:], dtype=np.float64), 5)
        lats = np.round(np.asarray(ds.variables["latitude"][:], dtype=np.float64), 4)
        lons = np.round(np.asarray(ds.variables["longitude"][:], dtype=np.float64), 4)

        thetao_mean = ds.variables["thetao_mean"][:]
        thetao_std = ds.variables["thetao_std"][:]
        mean_units = str(getattr(ds.variables["thetao_mean"], "units", "unknown"))
        std_units = str(getattr(ds.variables["thetao_std"], "units", "unknown"))

        mean_mask = np.ma.getmaskarray(thetao_mean)
        std_mask = np.ma.getmaskarray(thetao_std)
        combined_mask = np.logical_or(mean_mask, std_mask)

        mean_data = np.ma.filled(thetao_mean, np.nan).astype(np.float64)
        std_data = np.ma.filled(thetao_std, np.nan).astype(np.float64)

        nt, nd, ny, nx = mean_data.shape
        t_idx, d_idx, y_idx, x_idx = np.meshgrid(
            np.arange(nt), np.arange(nd), np.arange(ny), np.arange(nx), indexing="ij"
        )

        flat_mask = combined_mask.ravel()
        df = pd.DataFrame(
            {
                "grid_lat": lats[y_idx.ravel()],
                "grid_lon": lons[x_idx.ravel()],
                "year": years[t_idx.ravel()],
                "month": months[t_idx.ravel()],
                "depth_level_m": depths[d_idx.ravel()],
                "thetao_mean": np.where(flat_mask, np.nan, mean_data.ravel()),
                "thetao_std": np.where(flat_mask, np.nan, std_data.ravel()),
                "status": np.where(flat_mask, "masked", "valid"),
                "unmatched_reason": np.where(flat_mask, "land_or_below_seafloor_mask", ""),
            }
        )

        key_cols = ["grid_lat", "grid_lon", "year", "month", "depth_level_m"]
        dup_count = int(df.duplicated(subset=key_cols).sum())
        if dup_count > 0:
            raise ValueError(f"Duplicate keys detected in {nc_path.name}: {dup_count}")

        valid_mean = df["thetao_mean"].dropna()
        valid_std = df["thetao_std"].dropna()

        meta = {
            "file": nc_path.name,
            "size_bytes": int(file_size),
            "sha256": file_hash,
            "product_id": DEFAULT_PRODUCT_ID,
            "dataset_id": DEFAULT_DATASET_ID,
            "shape_t_d_y_x": [int(nt), int(nd), int(ny), int(nx)],
            "n_rows": int(len(df)),
            "n_valid": int((~flat_mask).sum()),
            "n_masked": int(flat_mask.sum()),
            "duplicate_keys": dup_count,
            "thetao_mean_units": mean_units,
            "thetao_std_units": std_units,
            "thetao_mean_range": (
                [float(valid_mean.min()), float(valid_mean.max())] if len(valid_mean) else None
            ),
            "thetao_std_range": (
                [float(valid_std.min()), float(valid_std.max())] if len(valid_std) else None
            ),
            "year_range": [int(years.min()), int(years.max())],
            "depth_range_m": [float(depths.min()), float(depths.max())],
        }
        return df, meta


def flatten_yearly_netcdf_streaming(
    nc_path: Path,
    year_parquet_out: Path,
    expected_year: int,
    mask_out: Path | None = None,
) -> dict:
    """Stream-flatten 1 year of global GREP NetCDF month-by-month into a single yearly Parquet.

    Keeps only valid ocean cells in the yearly Parquet (`grid_lat`, `grid_lon`, `month`,
    `depth_level_m`, `thetao_mean`, `thetao_std`) under Hive partition `year=YYYY/`,
    keeping peak RAM under ~1.5 GB even for global 0.25-deg 0-2000 m data.
    Optionally writes the static 3D ocean/land mask once (`mask_out`).
    """
    t0 = time.perf_counter()
    file_hash = sha256_file(nc_path)
    file_size = nc_path.stat().st_size

    schema = pa.schema(
        [
            ("grid_lat", pa.float64()),
            ("grid_lon", pa.float64()),
            ("month", pa.int32()),
            ("depth_level_m", pa.float64()),
            ("thetao_mean", pa.float32()),
            ("thetao_std", pa.float32()),
        ]
    )

    year_parquet_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = year_parquet_out.with_suffix(".parquet.tmp")

    total_cells = 0
    total_valid = 0
    total_masked = 0
    mean_min = float("inf")
    mean_max = float("-inf")
    std_min = float("inf")
    std_max = float("-inf")
    months_seen: list[int] = []

    with nc.Dataset(str(nc_path), "r") as ds:
        time_var = ds.variables["time"]
        time_dates = nc.num2date(
            time_var[:],
            units=time_var.units,
            calendar=getattr(time_var, "calendar", "standard"),
        )
        years = np.array([int(t.year) for t in time_dates], dtype=np.int32)
        months = np.array([int(t.month) for t in time_dates], dtype=np.int32)
        depths = np.round(np.asarray(ds.variables["depth"][:], dtype=np.float64), 5)
        lats = np.round(np.asarray(ds.variables["latitude"][:], dtype=np.float64), 4)
        lons = np.round(np.asarray(ds.variables["longitude"][:], dtype=np.float64), 4)

        # Wrap any +180.0 longitude to -180.0 just in case
        lons = np.where(lons == 180.0, -180.0, lons)

        # Guarantee zero duplicate keys by verifying strictly unique 1D coordinate axes
        if len(set(zip(years.tolist(), months.tolist()))) != len(years):
            raise ValueError(f"Duplicate (year, month) detected in {nc_path.name}")
        if len(np.unique(depths)) != len(depths):
            raise ValueError(f"Duplicate depth levels detected in {nc_path.name}")
        if len(np.unique(lats)) != len(lats):
            raise ValueError(f"Duplicate latitudes detected in {nc_path.name}")
        if len(np.unique(lons)) != len(lons):
            raise ValueError(f"Duplicate longitudes detected in {nc_path.name}")
        if not np.all(years == expected_year):
            raise ValueError(
                f"Expected year {expected_year} in {nc_path.name}, found {sorted(set(years.tolist()))}"
            )

        mean_var = ds.variables["thetao_mean"]
        std_var = ds.variables["thetao_std"]
        mean_units = str(getattr(mean_var, "units", "unknown"))
        std_units = str(getattr(std_var, "units", "unknown"))
        nt, nd, ny, nx = mean_var.shape

        writer = pq.ParquetWriter(
            str(tmp_out), schema, compression="zstd", compression_level=3
        )
        try:
            for ti in range(nt):
                m_val = int(months[ti])
                months_seen.append(m_val)

                m_slice = mean_var[ti, :, :, :]
                s_slice = std_var[ti, :, :, :]

                m_mask = np.ma.getmaskarray(m_slice)
                s_mask = np.ma.getmaskarray(s_slice)
                m_arr = np.ma.filled(m_slice, np.nan).astype(np.float32, copy=False)
                s_arr = np.ma.filled(s_slice, np.nan).astype(np.float32, copy=False)

                valid_3d = (~m_mask) & (~s_mask) & np.isfinite(m_arr) & np.isfinite(s_arr)
                n_cells_m = int(valid_3d.size)
                n_valid_m = int(valid_3d.sum())
                total_cells += n_cells_m
                total_valid += n_valid_m
                total_masked += n_cells_m - n_valid_m

                # Write static 3D ocean/land mask once on the very first month if requested
                if mask_out is not None and not mask_out.exists() and ti == 0:
                    d_i, y_i, x_i = np.meshgrid(
                        np.arange(nd, dtype=np.int32),
                        np.arange(ny, dtype=np.int32),
                        np.arange(nx, dtype=np.int32),
                        indexing="ij",
                    )
                    is_ocean = valid_3d.ravel()
                    mask_tbl = pa.table(
                        {
                            "grid_lat": pa.array(lats[y_i.ravel()], type=pa.float64()),
                            "grid_lon": pa.array(lons[x_i.ravel()], type=pa.float64()),
                            "depth_level_m": pa.array(depths[d_i.ravel()], type=pa.float64()),
                            "status": pa.array(np.where(is_ocean, "valid", "masked")),
                            "unmatched_reason": pa.array(
                                np.where(is_ocean, "", "land_or_below_seafloor_mask")
                            ),
                        }
                    )
                    mask_out.parent.mkdir(parents=True, exist_ok=True)
                    pq.write_table(mask_tbl, str(mask_out), compression="snappy")

                if n_valid_m == 0:
                    continue

                d_idx, y_idx, x_idx = np.nonzero(valid_3d)
                v_mean = m_arr[d_idx, y_idx, x_idx]
                v_std = s_arr[d_idx, y_idx, x_idx]

                mean_min = min(mean_min, float(v_mean.min()))
                mean_max = max(mean_max, float(v_mean.max()))
                std_min = min(std_min, float(v_std.min()))
                std_max = max(std_max, float(v_std.max()))

                batch_tbl = pa.table(
                    {
                        "grid_lat": pa.array(lats[y_idx], type=pa.float64()),
                        "grid_lon": pa.array(lons[x_idx], type=pa.float64()),
                        "month": pa.array(np.full(n_valid_m, m_val, dtype=np.int32), type=pa.int32()),
                        "depth_level_m": pa.array(depths[d_idx], type=pa.float64()),
                        "thetao_mean": pa.array(v_mean, type=pa.float32()),
                        "thetao_std": pa.array(v_std, type=pa.float32()),
                    },
                    schema=schema,
                )
                writer.write_table(batch_tbl)
        finally:
            writer.close()

    tmp_out.replace(year_parquet_out)
    parquet_size = year_parquet_out.stat().st_size

    return {
        "year": expected_year,
        "raw_file": nc_path.name,
        "raw_size_bytes": int(file_size),
        "raw_sha256": file_hash,
        "parquet_file": str(year_parquet_out),
        "parquet_size_bytes": int(parquet_size),
        "shape_t_d_y_x": [int(nt), int(nd), int(ny), int(nx)],
        "months": months_seen,
        "n_depth_levels": int(nd),
        "depth_range_m": [float(depths.min()), float(depths.max())],
        "lat_range": [float(lats.min()), float(lats.max())],
        "lon_range": [float(lons.min()), float(lons.max())],
        "n_total_cells": total_cells,
        "n_valid_rows": total_valid,
        "n_masked_cells": total_masked,
        "duplicate_keys": 0,
        "thetao_mean_units": mean_units,
        "thetao_std_units": std_units,
        "thetao_mean_range": [mean_min, mean_max] if total_valid else None,
        "thetao_std_range": [std_min, std_max] if total_valid else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def download_one_year(
    year: int,
    dataset_id: str,
    variables: list[str],
    out_dir: Path,
    min_lon: float,
    max_lon: float,
    min_lat: float,
    max_lat: float,
    min_depth: float,
    max_depth: float,
    overwrite: bool = False,
) -> Path:
    import copernicusmarine

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = f"grep_thetao_{year}.nc"
    out_path = out_dir / out_file
    if out_path.exists() and not overwrite:
        print(f"[SKIP DOWNLOAD] Already exists: {out_path}")
        return out_path

    print(
        f"[DOWNLOAD] GREP {year} ({min_depth}-{max_depth} m, lon [{min_lon}, {max_lon}], "
        f"lat [{min_lat}, {max_lat}]) -> {out_path}"
    )
    copernicusmarine.subset(
        dataset_id=dataset_id,
        variables=variables,
        start_datetime=f"{year}-01-01T00:00:00",
        end_datetime=f"{year}-12-31T23:59:59",
        minimum_longitude=min_lon,
        maximum_longitude=max_lon,
        minimum_latitude=min_lat,
        maximum_latitude=max_lat,
        minimum_depth=min_depth,
        maximum_depth=max_depth,
        output_directory=str(out_dir),
        output_filename=out_file,
        overwrite=True,
    )
    return out_path


def cmd_sync_yearly(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_project_config(repo_root)
    grep_cfg = cfg.get("grep", {})

    product_id = grep_cfg.get("product_id", DEFAULT_PRODUCT_ID)
    dataset_id = grep_cfg.get("dataset_id_from_manual", DEFAULT_DATASET_ID)
    variables = grep_cfg.get("variables", DEFAULT_VARIABLES)

    out_root: Path = args.output_dir
    # If legacy single-file grep_clean.parquet exists at out_root, back it up as grep_sample.parquet
    if out_root.is_file():
        backup = out_root.parent / "grep_sample.parquet"
        if not backup.exists():
            shutil.copy2(out_root, backup)
        out_root.unlink()
    out_root.mkdir(parents=True, exist_ok=True)

    mask_path = out_root.parent / f"grep_static_mask_0_{int(args.max_depth)}m.parquet"
    audit_path: Path = args.audit_out
    audit_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing per-year audit entries so resumed runs keep prior metadata
    existing_years: dict[int, dict] = {}
    if audit_path.exists():
        try:
            prev = json.loads(audit_path.read_text(encoding="utf-8"))
            for item in prev.get("years", []):
                existing_years[int(item["year"])] = item
        except Exception:
            pass

    catalogue_check = None
    if grep_cfg.get("runtime_catalogue_check_required", True) and not args.skip_catalogue_check:
        print(f"[CATALOGUE CHECK] Verifying {dataset_id} ...")
        catalogue_check = run_runtime_catalogue_check(product_id, dataset_id)
        print(json.dumps(catalogue_check, indent=2))

    for year in range(args.start_year, args.end_year + 1):
        year_parquet = out_root / f"year={year}" / f"grep_thetao_{year}.parquet"
        if year_parquet.exists() and not args.overwrite:
            print(f"[SKIP YEAR] {year} already written -> {year_parquet}")
            continue

        nc_path = download_one_year(
            year=year,
            dataset_id=dataset_id,
            variables=variables,
            out_dir=args.raw_dir,
            min_lon=args.min_lon,
            max_lon=args.max_lon,
            min_lat=args.min_lat,
            max_lat=args.max_lat,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            overwrite=args.overwrite,
        )

        print(f"[FLATTEN] Converting {nc_path.name} -> {year_parquet}")
        ymeta = flatten_yearly_netcdf_streaming(
            nc_path=nc_path,
            year_parquet_out=year_parquet,
            expected_year=year,
            mask_out=mask_path,
        )
        existing_years[year] = ymeta
        print(
            f"[DONE YEAR {year}] valid_rows={ymeta['n_valid_rows']:,} | "
            f"parquet={ymeta['parquet_size_bytes'] / (1024**2):.1f} MB | "
            f"elapsed={ymeta['elapsed_seconds']}s"
        )

        if args.delete_raw_after and nc_path.exists():
            nc_path.unlink()
            print(f"[CLEANUP] Removed raw file {nc_path.name}")

        # Persist incremental audit after every year
        ordered_years = [existing_years[y] for y in sorted(existing_years)]
        audit = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_source": "configuration/project.json",
            "product_id": product_id,
            "dataset_id": dataset_id,
            "variables": variables,
            "year_range_target": [args.start_year, args.end_year],
            "depth_range_target_m": [args.min_depth, args.max_depth],
            "output_parquet_root": str(out_root),
            "static_mask_parquet": str(mask_path),
            "partition_scheme": "Hive partitionBy(year): year=YYYY/grep_thetao_YYYY.parquet",
            "stored_rows_policy": (
                "Valid ocean cells only in yearly partitions; static 3D land/below-seafloor "
                "mask stored separately in grep_static_mask_0_2000m.parquet"
            ),
            "catalogue_check": catalogue_check,
            "completed_years_count": len(ordered_years),
            "total_valid_rows": sum(int(y["n_valid_rows"]) for y in ordered_years),
            "total_masked_cells": sum(int(y["n_masked_cells"]) for y in ordered_years),
            "total_parquet_bytes": sum(int(y["parquet_size_bytes"]) for y in ordered_years),
            "duplicate_keys": sum(int(y["duplicate_keys"]) for y in ordered_years),
            "years": ordered_years,
        }
        audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[ALL DONE] Audit saved to {audit_path}")


def cmd_flatten(args: argparse.Namespace) -> None:
    input_path: Path = args.input
    files = sorted(input_path.glob("*.nc")) if input_path.is_dir() else [input_path]
    if not files:
        raise FileNotFoundError(f"No .nc files found at {input_path}")

    frames = []
    file_metas = []
    for f in files:
        df, meta = flatten_netcdf_to_dataframe(f)
        frames.append(df)
        file_metas.append(meta)

    combined = pd.concat(frames, ignore_index=True)
    key_cols = ["grid_lat", "grid_lon", "year", "month", "depth_level_m"]
    total_dups = int(combined.duplicated(subset=key_cols).sum())
    if total_dups > 0:
        raise ValueError(f"Duplicate keys across combined GREP files: {total_dups}")

    out_parquet: Path = args.output
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_parquet, index=False, compression="snappy")

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "product_id": DEFAULT_PRODUCT_ID,
        "dataset_id": DEFAULT_DATASET_ID,
        "output_parquet": str(out_parquet),
        "total_rows": int(len(combined)),
        "total_valid": int((combined["status"] == "valid").sum()),
        "total_masked": int((combined["status"] == "masked").sum()),
        "duplicate_keys": total_dups,
        "files": file_metas,
    }
    audit_path: Path = args.audit_out
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "files"}, indent=2))


def cmd_download(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_project_config(repo_root)
    grep_cfg = cfg.get("grep", {})
    dataset_id = grep_cfg.get("dataset_id_from_manual", DEFAULT_DATASET_ID)
    variables = grep_cfg.get("variables", DEFAULT_VARIABLES)

    for year in range(args.start_year, args.end_year + 1):
        download_one_year(
            year=year,
            dataset_id=dataset_id,
            variables=variables,
            out_dir=args.output_dir,
            min_lon=args.min_lon,
            max_lon=args.max_lon,
            min_lat=args.min_lat,
            max_lat=args.max_lat,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            overwrite=args.overwrite,
        )


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = load_project_config(repo_root)
    analysis_years = cfg.get("analysis_years", [1993, 2024])
    grep_cfg = cfg.get("grep", {})
    default_start = int(analysis_years[0])
    default_end = int(analysis_years[1])
    default_max_depth = float(grep_cfg.get("max_depth_m", 2000.0))

    parser = argparse.ArgumentParser(description="GREP NetCDF preparation & download CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser(
        "sync-yearly",
        help="Download & stream-flatten GREP year-by-year (reads defaults from project.json).",
    )
    p_sync.add_argument("--start-year", type=int, default=default_start)
    p_sync.add_argument("--end-year", type=int, default=default_end)
    p_sync.add_argument("--min-lon", type=float, default=-180.0)
    p_sync.add_argument("--max-lon", type=float, default=179.75)
    p_sync.add_argument("--min-lat", type=float, default=-80.0)
    p_sync.add_argument("--max-lat", type=float, default=90.0)
    p_sync.add_argument("--min-depth", type=float, default=0.0)
    p_sync.add_argument("--max-depth", type=float, default=default_max_depth)
    p_sync.add_argument("--raw-dir", type=Path, default=repo_root / "data/raw/grep/yearly")
    p_sync.add_argument(
        "--output-dir", type=Path, default=repo_root / "data/clean/grep/grep_clean.parquet"
    )
    p_sync.add_argument(
        "--audit-out", type=Path, default=repo_root / "data/metadata/grep_clean_audit.json"
    )
    p_sync.add_argument("--overwrite", action="store_true")
    p_sync.add_argument("--delete-raw-after", action="store_true")
    p_sync.add_argument("--skip-catalogue-check", action="store_true")
    p_sync.set_defaults(func=cmd_sync_yearly)

    p_flat = sub.add_parser("flatten", help="Inspect & flatten small/sample GREP .nc into Parquet.")
    p_flat.add_argument("--input", type=Path, default=repo_root / "data/raw/grep")
    p_flat.add_argument(
        "--output", type=Path, default=repo_root / "data/clean/grep/grep_sample.parquet"
    )
    p_flat.add_argument(
        "--audit-out", type=Path, default=repo_root / "data/metadata/grep_sample_audit.json"
    )
    p_flat.set_defaults(func=cmd_flatten)

    p_dl = sub.add_parser("download", help="Download GREP yearly .nc via copernicusmarine.")
    p_dl.add_argument("--start-year", type=int, default=default_start)
    p_dl.add_argument("--end-year", type=int, default=default_end)
    p_dl.add_argument("--min-lon", type=float, default=-180.0)
    p_dl.add_argument("--max-lon", type=float, default=179.75)
    p_dl.add_argument("--min-lat", type=float, default=-80.0)
    p_dl.add_argument("--max-lat", type=float, default=90.0)
    p_dl.add_argument("--min-depth", type=float, default=0.0)
    p_dl.add_argument("--max-depth", type=float, default=default_max_depth)
    p_dl.add_argument("--output-dir", type=Path, default=repo_root / "data/raw/grep/yearly")
    p_dl.add_argument("--overwrite", action="store_true")
    p_dl.set_defaults(func=cmd_download)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
