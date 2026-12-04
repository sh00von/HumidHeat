"""
gee/01_extract_station_covariates.py
------------------------------------
Extracts GEE static and daily dynamic covariates at all QC-validated Bangladesh
meteorological stations (2003-2025) for training & validating BD-HumidHeat.

Key Methodological Detail:
- ERA5-Land hourly fields are aggregated strictly in Bangladesh Standard Time (UTC+6)
  so daily Tmax/Tmin/Tmean match station diurnal cycles.
- MODIS Terra (MOD11A1) & Aqua (MYD11A1) Day/Night LST are QC-masked (error <= 2K).
- Static covariates include Copernicus GLO-30 DEM, slope, distance to coast,
  and JRC permanent water fraction.
"""

from __future__ import annotations

import os
from pathlib import Path
import argparse
import concurrent.futures
import time
import ee
import pandas as pd
from tqdm import tqdm


def get_info_retry(ee_obj, max_retries: int = 6):
    """Call .getInfo() with exponential backoff on GEE 429 / transient errors."""
    for attempt in range(max_retries):
        try:
            return ee_obj.getInfo()
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = min(30.0, 2.5 * (2 ** attempt))
            tqdm.write(f"  [RETRY {attempt+1}/{max_retries}] GEE transient error ({str(exc)[:80]}), waiting {wait:.1f}s...")
            time.sleep(wait)

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
GEE_OUT_DIR = INTERIM_DIR / "gee_station_extracts"
GEE_OUT_DIR.mkdir(parents=True, exist_ok=True)
GEE_PROJECT = os.environ.get("GEE_PROJECT", "your-gee-project-id")


def init_ee(project: str = GEE_PROJECT) -> None:
    try:
        ee.Initialize(project=project)
        print(f"GEE initialized with project: {project}", flush=True)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)
        print(f"GEE authenticated & initialized with project: {project}", flush=True)


def load_station_fc(min_valid_days: int = 365) -> tuple[ee.FeatureCollection, pd.DataFrame]:
    summ = pd.read_csv(INTERIM_DIR / "bd_station_qc_summary.csv", dtype={"station_id": str})
    summ = summ[summ["valid_days_t"] >= min_valid_days].copy()
    feats = [
        ee.Feature(
            ee.Geometry.Point([float(r["lon"]), float(r["lat"])]),
            {"station_id": str(r["station_id"]), "station_name": str(r["station_name"])},
        )
        for _, r in summ.iterrows()
    ]
    return ee.FeatureCollection(feats), summ


def extract_static_covariates(stations_fc: ee.FeatureCollection) -> pd.DataFrame:
    """Extract DEM elevation, slope, JRC permanent water fraction, and distance to coast."""
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 1000)
    slope = ee.Terrain.slope(dem).rename("slope_deg")

    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    water_frac = jrc.gte(50).reduceNeighborhood(
        reducer=ee.Reducer.mean(), kernel=ee.Kernel.circle(1000, "meters")
    ).rename("water_frac_1km")

    # Ocean mask proxy: Bay of Bengal south of Bangladesh (IGBP class 17 = Water Bodies, masked to ocean)
    land = ee.ImageCollection("MODIS/061/MCD12Q1").sort("system:time_start", False).first().select("LC_Type1")
    ocean = land.eq(17).And(dem.lte(1))
    dist_coast = ocean.fastDistanceTransform(1024).sqrt().multiply(
        ee.Image.pixelArea().sqrt()
    ).divide(1000.0).rename("dist_coast_km")

    static_img = ee.Image.cat([dem.rename("dem_m"), slope, water_frac, dist_coast])
    sampled = static_img.reduceRegions(
        collection=stations_fc, reducer=ee.Reducer.mean(), scale=1000
    ).getInfo()

    rows = [f["properties"] for f in sampled["features"]]
    df = pd.DataFrame(rows)
    out_path = GEE_OUT_DIR / "station_static_covariates.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved static covariates ({len(df)} stations) -> {out_path}", flush=True)
    return df


def mask_modis_lst(img: ee.Image, lst_band: str, qc_band: str) -> ee.Image:
    """Keep mandatory QA 00 or 01 (good quality, error <= 2K) and convert to Celsius."""
    qc = img.select(qc_band)
    good = qc.bitwiseAnd(3).lte(1)
    return img.select(lst_band).updateMask(good).multiply(0.02).subtract(273.15)


def extract_era5_bst_year(stations_fc: ee.FeatureCollection, year: int) -> pd.DataFrame:
    """
    Extract daily UTC+6 (BST) ERA5-Land meteorological summaries at station points for 1 year.
    Chunked by quarter (~91 days * 36 stations = ~3,276 < 5,000 GEE limit) for 3x faster speed.
    """
    era5_h = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY")
    quarters = [
        (f"{year}-01-01", f"{year}-04-01"),
        (f"{year}-04-01", f"{year}-07-01"),
        (f"{year}-07-01", f"{year}-10-01"),
        (f"{year}-10-01", f"{year + 1}-01-01"),
    ]
    all_rows = []

    for q_start_s, q_end_s in quarters:
        q_start = ee.Date(q_start_s)
        q_end = ee.Date(q_end_s)
        n_days = q_end.difference(q_start, "day").round()

        def daily_img(d_offset):
            # BST day [00:00, 24:00) BST == [18:00 prev day, 18:00 curr day) UTC
            bst_day = q_start.advance(d_offset, "day")
            utc_start = bst_day.advance(-6, "hour")
            utc_end = utc_start.advance(24, "hour")
            day_col = era5_h.filterDate(utc_start, utc_end)

            t2m = day_col.select("temperature_2m")
            td2m = day_col.select("dewpoint_temperature_2m")
            tskin = day_col.select("skin_temperature")
            ssrd = day_col.select("surface_solar_radiation_downwards_hourly")
            u10 = day_col.select("u_component_of_wind_10m")
            v10 = day_col.select("v_component_of_wind_10m")
            swvl1 = day_col.select("volumetric_soil_water_layer_1")

            img = ee.Image.cat([
                t2m.mean().subtract(273.15).rename("era5_tmean_c"),
                t2m.max().subtract(273.15).rename("era5_tmax_c"),
                t2m.min().subtract(273.15).rename("era5_tmin_c"),
                td2m.mean().subtract(273.15).rename("era5_td_c"),
                tskin.mean().subtract(273.15).rename("era5_tskin_c"),
                ssrd.sum().divide(1e6).rename("era5_ssrd_mj"),
                u10.mean().hypot(v10.mean()).rename("era5_wind_ms"),
                swvl1.mean().rename("era5_swvl1"),
            ]).set("date_bst", bst_day.format("YYYY-MM-dd"))
            return img

        day_col_bst = ee.ImageCollection(ee.List.sequence(0, n_days.subtract(1)).map(daily_img))

        def sample_day(img):
            date_str = img.get("date_bst")
            return img.reduceRegions(
                collection=stations_fc, reducer=ee.Reducer.first(), scale=9000
            ).map(lambda f: f.set("date_bst", date_str))

        fc_q = day_col_bst.map(sample_day).flatten()
        info = get_info_retry(fc_q)
        all_rows.extend([f["properties"] for f in info["features"]])

    df = pd.DataFrame(all_rows)
    out_path = GEE_OUT_DIR / f"era5_bst_{year}.parquet"
    df.to_parquet(out_path, index=False)
    return df


def extract_modis_lst_year(stations_fc: ee.FeatureCollection, year: int) -> pd.DataFrame:
    """Extract daily MODIS Terra & Aqua Day/Night LST at station points (chunked by quarter to stay <5000 elements)."""
    quarters = [
        (f"{year}-01-01", f"{year}-04-01"),
        (f"{year}-04-01", f"{year}-07-01"),
        (f"{year}-07-01", f"{year}-10-01"),
        (f"{year}-10-01", f"{year + 1}-01-01"),
    ]

    def sample_collection(col_id: str, prefix: str) -> pd.DataFrame:
        rows = []
        for q_start, q_end in quarters:
            col = ee.ImageCollection(col_id).filterDate(q_start, q_end)

            def per_img(img):
                d_str = img.date().format("YYYY-MM-dd")
                day_lst = mask_modis_lst(img, "LST_Day_1km", "QC_Day").rename(f"{prefix}_lst_day_c")
                night_lst = mask_modis_lst(img, "LST_Night_1km", "QC_Night").rename(f"{prefix}_lst_night_c")
                return ee.Image.cat([day_lst, night_lst]).reduceRegions(
                    collection=stations_fc, reducer=ee.Reducer.first(), scale=1000
                ).map(lambda f: f.set("date_bst", d_str))

            info = get_info_retry(col.map(per_img).flatten())
            rows.extend([f["properties"] for f in info["features"]])
        return pd.DataFrame(rows)

    df_t = sample_collection("MODIS/061/MOD11A1", "terra").reindex(
        columns=["station_id", "date_bst", "terra_lst_day_c", "terra_lst_night_c"]
    )
    df_a = sample_collection("MODIS/061/MYD11A1", "aqua").reindex(
        columns=["station_id", "date_bst", "aqua_lst_day_c", "aqua_lst_night_c"]
    )

    merged = pd.merge(df_t, df_a, on=["station_id", "date_bst"], how="outer")
    out_path = GEE_OUT_DIR / f"modis_lst_{year}.parquet"
    merged.to_parquet(out_path, index=False)
    return merged


def extract_modis_ndvi_year(stations_fc: ee.FeatureCollection, year: int) -> pd.DataFrame:
    """Extract 16-day MODIS Terra NDVI & EVI (MOD13A2) at station points."""
    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"
    col = ee.ImageCollection("MODIS/061/MOD13A2").filterDate(start, end)

    def per_img(img):
        d_str = img.date().format("YYYY-MM-dd")
        ndvi = img.select("NDVI").multiply(0.0001).rename("modis_ndvi")
        evi = img.select("EVI").multiply(0.0001).rename("modis_evi")
        return ee.Image.cat([ndvi, evi]).reduceRegions(
            collection=stations_fc, reducer=ee.Reducer.first(), scale=1000
        ).map(lambda f: f.set("date_bst", d_str))

    info = get_info_retry(col.map(per_img).flatten())
    df = pd.DataFrame([f["properties"] for f in info["features"]])
    cols = [c for c in ["station_id", "date_bst", "modis_ndvi", "modis_evi"] if c in df.columns]
    df = df[cols]
    out_path = GEE_OUT_DIR / f"modis_ndvi_{year}.parquet"
    df.to_parquet(out_path, index=False)
    return df


def process_year(stations_fc: ee.FeatureCollection, yr: int) -> str:
    era5_file = GEE_OUT_DIR / f"era5_bst_{yr}.parquet"
    modis_file = GEE_OUT_DIR / f"modis_lst_{yr}.parquet"
    ndvi_file = GEE_OUT_DIR / f"modis_ndvi_{yr}.parquet"

    parts = []
    if not era5_file.exists():
        df_e = extract_era5_bst_year(stations_fc, yr)
        parts.append(f"ERA5={len(df_e):,}")
    else:
        parts.append("ERA5=cached")

    if not modis_file.exists():
        df_m = extract_modis_lst_year(stations_fc, yr)
        parts.append(f"LST={len(df_m):,}")
    else:
        parts.append("LST=cached")

    if not ndvi_file.exists():
        df_n = extract_modis_ndvi_year(stations_fc, yr)
        parts.append(f"NDVI={len(df_n):,}")
    else:
        parts.append("NDVI=cached")

    return f"[{yr}] " + " | ".join(parts)


def main(start_year: int = 2003, end_year: int = 2025, project: str = GEE_PROJECT, workers: int = 6) -> None:
    init_ee(project=project)
    stations_fc, summ = load_station_fc(min_valid_days=365)
    print(f"Loaded {len(summ)} QC-validated BD stations (>=365 valid days) into GEE.", flush=True)

    static_file = GEE_OUT_DIR / "station_static_covariates.csv"
    if not static_file.exists():
        print("Extracting static terrain/water/coast covariates...", flush=True)
        extract_static_covariates(stations_fc)
    else:
        print(f"Static covariates already cached -> {static_file}", flush=True)

    years = list(range(start_year, end_year + 1))
    print(f"Extracting {len(years)} years ({start_year}-{end_year}) in parallel (workers={workers})...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        fut_to_yr = {ex.submit(process_year, stations_fc, yr): yr for yr in years}
        pbar = tqdm(concurrent.futures.as_completed(fut_to_yr), total=len(years), desc="GEE Parallel Extract", unit="yr")
        for fut in pbar:
            yr = fut_to_yr[fut]
            msg = fut.result()
            pbar.set_postfix_str(f"done={yr}")
            tqdm.write(f"  {msg}")

    print("GEE station covariate extraction complete!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2003)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--project", type=str, default=GEE_PROJECT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(start_year=args.start_year, end_year=args.end_year, project=args.project, workers=args.workers)
