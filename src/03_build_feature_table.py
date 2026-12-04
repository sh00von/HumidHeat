"""
03_build_feature_table.py
-------------------------
Merges WMO-QC'd Bangladesh daily station observations (2003-2025) with GEE-extracted:
- Daily UTC+6 ERA5-Land meteorology
- Daily MODIS Terra & Aqua Day/Night LST
- Linearly interpolated 16-day MODIS NDVI & EVI
- Static terrain, permanent water fraction, and coast distance
- Cyclical Day-of-Year (DOY) encodings and target residuals (Station - ERA5-Land)

Output:
- data/interim/bd_station_ml_dataset.parquet
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfsp_utils import add_rfsp_anchors

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
GEE_DIR = INTERIM_DIR / "gee_station_extracts"


def load_yearly_parquets(pattern: str, desc: str) -> pd.DataFrame:
    files = sorted(GEE_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {GEE_DIR}")
    dfs = []
    for f in tqdm(files, desc=desc, unit="file"):
        dfs.append(pd.read_parquet(f))
    out = pd.concat(dfs, ignore_index=True)
    out["station_id"] = out["station_id"].astype(str)
    out["date_bst"] = pd.to_datetime(out["date_bst"])
    return out


def main() -> None:
    print("Loading QC-validated Bangladesh station daily table...", flush=True)
    st = pd.read_parquet(INTERIM_DIR / "bd_stations_daily_qc.parquet")
    st["station_id"] = st["station_id"].astype(str)
    st["date_bst"] = pd.to_datetime(st["date_bst"]).dt.tz_localize(None)

    static = pd.read_csv(GEE_DIR / "station_static_covariates.csv", dtype={"station_id": str})
    static_cols = [c for c in ["station_id", "dem_m", "slope_deg", "water_frac_1km", "dist_coast_km"] if c in static.columns]
    static = static[static_cols].drop_duplicates(subset=["station_id"])

    era5 = load_yearly_parquets("era5_bst_*.parquet", "Load ERA5-Land BST")
    era5_cols = [
        "station_id", "date_bst",
        "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_td_c",
        "era5_tskin_c", "era5_ssrd_mj", "era5_wind_ms", "era5_swvl1",
    ]
    era5 = era5[[c for c in era5_cols if c in era5.columns]].drop_duplicates(subset=["station_id", "date_bst"])

    lst = load_yearly_parquets("modis_lst_*.parquet", "Load MODIS LST")
    lst = lst.drop_duplicates(subset=["station_id", "date_bst"])

    ndvi = load_yearly_parquets("modis_ndvi_*.parquet", "Load MODIS NDVI")
    ndvi = ndvi.drop_duplicates(subset=["station_id", "date_bst"]).sort_values(["station_id", "date_bst"])

    print("Interpolating 16-day MODIS NDVI/EVI to daily per station...", flush=True)
    # Build complete daily grid per station from era5 dates, merge NDVI, interpolate linearly
    base_grid = era5[["station_id", "date_bst"]].drop_duplicates().sort_values(["station_id", "date_bst"])
    ndvi_daily = base_grid.merge(ndvi, on=["station_id", "date_bst"], how="left")
    ndvi_daily["modis_ndvi"] = ndvi_daily.groupby("station_id")["modis_ndvi"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    ndvi_daily["modis_evi"] = ndvi_daily.groupby("station_id")["modis_evi"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )

    print("Merging all covariates into unified ML dataset...", flush=True)
    df = (
        st.merge(static, on="station_id", how="left")
        .merge(era5, on=["station_id", "date_bst"], how="left")
        .merge(lst, on=["station_id", "date_bst"], how="left")
        .merge(ndvi_daily, on=["station_id", "date_bst"], how="left")
    )

    # Derived ERA5 physical features
    df["era5_dewpoint_dep_c"] = np.maximum(0.0, df["era5_tmean_c"] - df["era5_td_c"])
    df["era5_dtr_c"] = df["era5_tmax_c"] - df["era5_tmin_c"]

    # Combined MODIS day/night LST (average of Terra+Aqua when both exist, else whichever is valid)
    df["modis_lst_day_c"] = df[["terra_lst_day_c", "aqua_lst_day_c"]].mean(axis=1)
    df["modis_lst_night_c"] = df[["terra_lst_night_c", "aqua_lst_night_c"]].mean(axis=1)
    df["modis_lst_day_anom_c"] = df["modis_lst_day_c"] - df["era5_tskin_c"]
    df["modis_lst_night_anom_c"] = df["modis_lst_night_c"] - df["era5_tskin_c"]
    df["lst_clear_flag"] = (
        df["modis_lst_day_c"].notna().astype(int) + df["modis_lst_night_c"].notna().astype(int)
    )  # 0=full cloud, 1=partial, 2=day+night clear

    # Temporal cyclical encodings + RFsp continuous radial anchor distances
    doy = df["date_bst"].dt.dayofyear
    df["year"] = df["date_bst"].dt.year
    df["month"] = df["date_bst"].dt.month
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    df = add_rfsp_anchors(df)

    # Target residuals (Station - ERA5-Land) for Stage 2 residual downscaling
    df["res_tmean_c"] = df["tmean_c"] - df["era5_tmean_c"]
    df["res_tmax_c"] = df["tmax_c"] - df["era5_tmax_c"]
    df["res_tmin_c"] = df["tmin_c"] - df["era5_tmin_c"]
    df["res_dewpoint_dep_c"] = df["dewpoint_dep_c"] - df["era5_dewpoint_dep_c"]

    out_path = INTERIM_DIR / "bd_station_ml_dataset.parquet"
    df.to_parquet(out_path, index=False)

    print(f"\nMerged ML dataset saved -> {out_path}", flush=True)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns", flush=True)
    print(f"ERA5-Land match rate: {df['era5_tmean_c'].notna().mean() * 100:.2f}%", flush=True)
    print(f"MODIS Day LST clear-sky rate: {df['modis_lst_day_c'].notna().mean() * 100:.2f}%", flush=True)
    print(f"MODIS Night LST clear-sky rate: {df['modis_lst_night_c'].notna().mean() * 100:.2f}%", flush=True)
    print("\nBaseline Raw ERA5-Land RMSE vs BD Stations (before ML downscaling):", flush=True)
    for col_st, col_e5, label in [
        ("tmean_c", "era5_tmean_c", "Tmean"),
        ("tmax_c", "era5_tmax_c", "Tmax"),
        ("tmin_c", "era5_tmin_c", "Tmin"),
        ("td_mean_c", "era5_td_c", "Td (Dewpoint)"),
    ]:
        sub = df[[col_st, col_e5]].dropna()
        rmse = float(np.sqrt(np.mean((sub[col_st] - sub[col_e5]) ** 2)))
        bias = float(np.mean(sub[col_e5] - sub[col_st]))
        print(f"  {label:<14} | RMSE = {rmse:.3f} C | Bias (ERA5 - Obs) = {bias:+.3f} C | N = {len(sub):,}", flush=True)


if __name__ == "__main__":
    main()
