"""
gee/02_extract_64districts_covariates.py
----------------------------------------
High-speed, month-parallel GEE extraction for all 64 Districts of Bangladesh (2003-2025).

Optimizations applied:
1. Pre-filters ERA5-Land hourly collection once per month before daily aggregation.
2. Uses ImageCollection.toBands() to run ONE single-pass reduceRegions() per month.
3. Combines Terra & Aqua MODIS LST at scale=3000m (district-mean accurate, 2.5x faster).
4. Parallelizes at the month-task level (workers=5) with per-month parquet caching
   and exponential-backoff retry on GEE transient errors.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time
import os
from pathlib import Path
import ee
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
DIST_GEE_DIR = INTERIM_DIR / "gee_64districts"
CACHE_DIR = DIST_GEE_DIR / "monthly_cache"
DIST_GEE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
GEE_PROJECT = os.environ.get("GEE_PROJECT", "your-gee-project-id")


def get_info_retry(ee_obj, max_retries: int = 7):
    for attempt in range(max_retries):
        try:
            return ee_obj.getInfo()
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            wait = min(30.0, 2.0 * (2 ** attempt))
            tqdm.write(f"  [RETRY {attempt+1}/{max_retries}] GEE error ({str(exc)[:75]}), wait {wait:.1f}s...")
            time.sleep(wait)


def init_ee(project: str = GEE_PROJECT) -> None:
    ee.Initialize(project=project)
    print(f"GEE initialized with project: {project}", flush=True)


def get_bd_64_districts() -> ee.FeatureCollection:
    fc = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(ee.Filter.eq("ADM0_NAME", "Bangladesh"))

    def add_meta(f):
        geom = f.geometry().simplify(1500)
        c = geom.centroid(1000).coordinates()
        return ee.Feature(geom, {
            "ADM1_NAME": f.get("ADM1_NAME"),
            "ADM2_NAME": f.get("ADM2_NAME"),
            "ADM2_CODE": f.get("ADM2_CODE"),
            "lon": c.get(0),
            "lat": c.get(1),
        })

    return fc.map(add_meta)


def extract_static_districts(dist_fc: ee.FeatureCollection) -> pd.DataFrame:
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 1000)
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    water_frac = jrc.gte(50).rename("water_frac_1km")

    land = ee.ImageCollection("MODIS/061/MCD12Q1").sort("system:time_start", False).first().select("LC_Type1")
    ocean = land.eq(17).And(dem.lte(1))
    dist_coast = ocean.fastDistanceTransform(1024).sqrt().multiply(
        ee.Image.pixelArea().sqrt()
    ).divide(1000.0).rename("dist_coast_km")

    wpop = (
        ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
        .filter(ee.Filter.eq("country", "BGD"))
        .filter(ee.Filter.eq("year", 2020))
        .first()
        .unmask(0)
        .rename("pop_2020")
    )

    mean_img = ee.Image.cat([dem.rename("dem_m"), slope, water_frac, dist_coast])
    mean_info = get_info_retry(mean_img.reduceRegions(dist_fc, ee.Reducer.mean(), scale=1000))
    pop_info = get_info_retry(wpop.reduceRegions(dist_fc, ee.Reducer.sum(), scale=100, tileScale=4))

    df_m = pd.DataFrame([f["properties"] for f in mean_info["features"]])
    df_p = pd.DataFrame([{"ADM2_CODE": f["properties"]["ADM2_CODE"], "pop_2020": f["properties"]["sum"]} for f in pop_info["features"]])
    df = df_m.merge(df_p, on="ADM2_CODE", how="left").sort_values(["ADM1_NAME", "ADM2_NAME"]).reset_index(drop=True)

    out_path = DIST_GEE_DIR / "bd_64districts_static.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved static + WorldPop covariates for {len(df)} BD districts -> {out_path}", flush=True)
    return df


def unpack_tobands(features: list[dict], expected_vars: list[str]) -> pd.DataFrame:
    rows = []
    for feat in features:
        props = feat["properties"]
        adm2 = props["ADM2_CODE"]
        by_date: dict[str, dict] = {}
        for k, v in props.items():
            if not k.startswith("D") or "_" not in k:
                continue
            d_part, var_name = k.split("_", 1)
            if len(d_part) != 9 or not d_part[1:].isdigit():
                continue
            if var_name not in expected_vars:
                continue
            d_str = f"{d_part[1:5]}-{d_part[5:7]}-{d_part[7:9]}"
            rec = by_date.setdefault(d_str, {"ADM2_CODE": adm2, "date_bst": d_str})
            rec[var_name] = v
        rows.extend(by_date.values())
    return pd.DataFrame(rows)


def extract_era5_month(dist_fc: ee.FeatureCollection, year: int, month: int) -> Path:
    out_path = CACHE_DIR / f"era5_{year}_{month:02d}.parquet"
    if out_path.exists():
        return out_path

    w_start = ee.Date.fromYMD(year, month, 1)
    w_end = w_start.advance(1, "month")
    n_days = w_end.difference(w_start, "day").round()

    # Pre-filter ERA5-Land once for the whole month (UTC+6 shifted)
    era5_m = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterDate(
        w_start.advance(-6, "hour"), w_end.advance(18, "hour")
    )

    vars_list = [
        "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_td_c",
        "era5_tskin_c", "era5_ssrd_mj", "era5_wind_ms", "era5_swvl1",
    ]

    def daily_img(d_offset):
        bst_day = w_start.advance(d_offset, "day")
        utc_start = bst_day.advance(-6, "hour")
        dc = era5_m.filterDate(utc_start, utc_start.advance(24, "hour"))
        dc_mean = dc.select([
            "temperature_2m", "dewpoint_temperature_2m", "skin_temperature",
            "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1"
        ]).mean()
        t2m = dc.select("temperature_2m")

        img = ee.Image.cat([
            dc_mean.select("temperature_2m").subtract(273.15).rename("era5_tmean_c"),
            t2m.max().subtract(273.15).rename("era5_tmax_c"),
            t2m.min().subtract(273.15).rename("era5_tmin_c"),
            dc_mean.select("dewpoint_temperature_2m").subtract(273.15).rename("era5_td_c"),
            dc_mean.select("skin_temperature").subtract(273.15).rename("era5_tskin_c"),
            dc.select("surface_solar_radiation_downwards_hourly").sum().divide(1e6).rename("era5_ssrd_mj"),
            dc_mean.select("u_component_of_wind_10m").hypot(dc_mean.select("v_component_of_wind_10m")).rename("era5_wind_ms"),
            dc_mean.select("volumetric_soil_water_layer_1").rename("era5_swvl1"),
        ])
        return img.set("system:index", bst_day.format("'D'YYYYMMdd"))

    stacked = ee.ImageCollection(ee.List.sequence(0, n_days.subtract(1)).map(daily_img)).toBands()
    info = get_info_retry(stacked.reduceRegions(collection=dist_fc, reducer=ee.Reducer.mean(), scale=9000))
    df = unpack_tobands(info["features"], vars_list)
    df.to_parquet(out_path, index=False)
    return out_path


def mask_modis_lst(img: ee.Image, lst_band: str, qc_band: str) -> ee.Image:
    qc = img.select(qc_band)
    good = qc.bitwiseAnd(3).lte(1)
    return img.select(lst_band).updateMask(good).multiply(0.02).subtract(273.15)


def extract_lst_month(dist_fc: ee.FeatureCollection, year: int, month: int) -> Path:
    out_path = CACHE_DIR / f"lst_{year}_{month:02d}.parquet"
    if out_path.exists():
        return out_path

    w_start = ee.Date.fromYMD(year, month, 1)
    w_end = w_start.advance(1, "month")

    def pull_col(col_id: str, prefix: str) -> pd.DataFrame:
        v_day, v_night = f"{prefix}_lst_day_c", f"{prefix}_lst_night_c"
        col = ee.ImageCollection(col_id).filterDate(w_start, w_end)

        def per_img(img):
            return ee.Image.cat([
                mask_modis_lst(img, "LST_Day_1km", "QC_Day").rename(v_day),
                mask_modis_lst(img, "LST_Night_1km", "QC_Night").rename(v_night),
            ]).set("system:index", img.date().format("'D'YYYYMMdd"))

        stacked = col.map(per_img).toBands()
        info = get_info_retry(stacked.reduceRegions(collection=dist_fc, reducer=ee.Reducer.mean(), scale=3000))
        return unpack_tobands(info["features"], [v_day, v_night]).reindex(
            columns=["ADM2_CODE", "date_bst", v_day, v_night]
        )

    df_t = pull_col("MODIS/061/MOD11A1", "terra")
    df_a = pull_col("MODIS/061/MYD11A1", "aqua")
    merged = pd.merge(df_t, df_a, on=["ADM2_CODE", "date_bst"], how="outer")
    merged.to_parquet(out_path, index=False)
    return out_path


def extract_ndvi_year(dist_fc: ee.FeatureCollection, year: int) -> Path:
    out_path = DIST_GEE_DIR / f"dist_modis_ndvi_{year}.parquet"
    if out_path.exists():
        return out_path

    col = ee.ImageCollection("MODIS/061/MOD13A2").filterDate(f"{year}-01-01", f"{year + 1}-01-01")

    def per_img(img):
        return ee.Image.cat([
            img.select("NDVI").multiply(0.0001).rename("modis_ndvi"),
            img.select("EVI").multiply(0.0001).rename("modis_evi"),
        ]).set("system:index", img.date().format("'D'YYYYMMdd"))

    stacked = col.map(per_img).toBands()
    info = get_info_retry(stacked.reduceRegions(collection=dist_fc, reducer=ee.Reducer.mean(), scale=3000))
    df = unpack_tobands(info["features"], ["modis_ndvi", "modis_evi"]).reindex(
        columns=["ADM2_CODE", "date_bst", "modis_ndvi", "modis_evi"]
    )
    df.to_parquet(out_path, index=False)
    return out_path


def run_task(dist_fc: ee.FeatureCollection, kind: str, year: int, month: int | None) -> str:
    if kind == "ndvi":
        extract_ndvi_year(dist_fc, year)
        return f"NDVI {year}"
    elif kind == "era5":
        extract_era5_month(dist_fc, year, month)
        return f"ERA5 {year}-{month:02d}"
    elif kind == "lst":
        extract_lst_month(dist_fc, year, month)
        return f"LST {year}-{month:02d}"
    raise ValueError(kind)


def consolidate_years(start_year: int, end_year: int) -> None:
    print("Consolidating monthly caches into yearly parquets...", flush=True)
    for yr in range(start_year, end_year + 1):
        e_out = DIST_GEE_DIR / f"dist_era5_bst_{yr}.parquet"
        if not e_out.exists():
            e_files = [CACHE_DIR / f"era5_{yr}_{m:02d}.parquet" for m in range(1, 13)]
            df_e = pd.concat([pd.read_parquet(f) for f in e_files if f.exists()], ignore_index=True)
            df_e = df_e.sort_values(["ADM2_CODE", "date_bst"]).reset_index(drop=True)
            df_e.to_parquet(e_out, index=False)

        l_out = DIST_GEE_DIR / f"dist_modis_lst_{yr}.parquet"
        if not l_out.exists():
            l_files = [CACHE_DIR / f"lst_{yr}_{m:02d}.parquet" for m in range(1, 13)]
            df_l = pd.concat([pd.read_parquet(f) for f in l_files if f.exists()], ignore_index=True)
            df_l = df_l.sort_values(["ADM2_CODE", "date_bst"]).reset_index(drop=True)
            df_l.to_parquet(l_out, index=False)
    print("Yearly consolidation complete!", flush=True)


def main(start_year: int = 2003, end_year: int = 2025, workers: int = 5, project: str = GEE_PROJECT) -> None:
    init_ee(project)
    dist_fc = get_bd_64_districts()

    static_file = DIST_GEE_DIR / "bd_64districts_static.csv"
    if not static_file.exists():
        extract_static_districts(dist_fc)
    else:
        print(f"Static covariates cached -> {static_file}", flush=True)

    tasks = []
    for yr in range(start_year, end_year + 1):
        if not (DIST_GEE_DIR / f"dist_modis_ndvi_{yr}.parquet").exists():
            tasks.append(("ndvi", yr, None))
        if not (DIST_GEE_DIR / f"dist_era5_bst_{yr}.parquet").exists():
            for m in range(1, 13):
                if not (CACHE_DIR / f"era5_{yr}_{m:02d}.parquet").exists():
                    tasks.append(("era5", yr, m))
        if not (DIST_GEE_DIR / f"dist_modis_lst_{yr}.parquet").exists():
            for m in range(1, 13):
                if not (CACHE_DIR / f"lst_{yr}_{m:02d}.parquet").exists():
                    tasks.append(("lst", yr, m))

    print(f"Scheduled {len(tasks)} GEE month/year tasks ({start_year}-{end_year}, workers={workers})...", flush=True)
    if tasks:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_task, dist_fc, k, y, m) for k, y, m in tasks]
            pbar = tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="64-District GEE", unit="task")
            for fut in pbar:
                label = fut.result()
                pbar.set_postfix_str(label)

    consolidate_years(start_year, end_year)
    print("64-district GEE covariate extraction complete!", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start-year", type=int, default=2003)
    p.add_argument("--end-year", type=int, default=2025)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--project", type=str, default=GEE_PROJECT)
    args = p.parse_args()
    main(args.start_year, args.end_year, args.workers, args.project)
