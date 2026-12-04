"""
gee/03_generate_1km_spatial_grids.py
------------------------------------
Generates National 1 km All-Weather BD-HumidHeat GeoTIFF maps (and NetCDF)
for:
1. Historic Extreme Heatwave Peak Days:
   - 2023-04-15 (April 2023 Dhaka 40.6C heatwave)
   - 2024-04-29 (April 2024 historic national heatwave)
2. Pre-Monsoon (MAM) Decadal Climatologies & Warming Delta:
   - Early Decade (2003-2012 MAM mean)
   - Recent Decade (2015-2024 MAM mean)
   - Decadal Shift (Recent - Early)

Outputs in data/processed/spatial_1km/:
- BD_HumidHeat_1km_2023-04-15.tif (multi-band: Tmean, Tmax, Tmin, Td, RH, Tw, HI, sWBGT, PI90_Tmax, LST_Day, LST_Night)
- BD_HumidHeat_1km_2024-04-29.tif
- BD_HumidHeat_1km_MAM_Climatology_2003_2012.tif
- BD_HumidHeat_1km_MAM_Climatology_2015_2024.tif
- BD_HumidHeat_1km_MAM_Warming_Delta.tif
"""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
import os
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

import ee
import lightgbm as lgb
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
import rasterio
import requests
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from rfsp_utils import add_rfsp_anchors
INTERIM_DIR = ROOT / "data" / "interim"
MODELS_DIR = INTERIM_DIR / "models"
OUT_DIR = ROOT / "data" / "processed" / "spatial_1km"
OUT_DIR.mkdir(parents=True, exist_ok=True)
GEE_PROJECT = os.environ.get("GEE_PROJECT", "your-gee-project-id")

_spec_qc = spec_from_file_location("qc_mod", str(ROOT / "src" / "02_qc_stations.py"))
_qc = module_from_spec(_spec_qc)
_spec_qc.loader.exec_module(_qc)

_spec_s1 = spec_from_file_location("s1_mod", str(ROOT / "src" / "04_stage1_lst_gapfill.py"))
_s1 = module_from_spec(_spec_s1)
_spec_s1.loader.exec_module(_s1)

_spec_s2 = spec_from_file_location("s2_mod", str(ROOT / "src" / "05_stage2_3_train_validate.py"))
_s2 = module_from_spec(_spec_s2)
_spec_s2.loader.exec_module(_s2)

STAGE1_FEATURES = _s1.STAGE1_FEATURES
STAGE2_FEATURES = _s2.STAGE2_FEATURES

STATIC_BANDS = ["dem_m", "slope_deg", "water_frac_1km", "dist_coast_km", "lat", "lon", "bd_mask"]
DYN_BANDS = [
    "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_td_c",
    "era5_tskin_c", "era5_ssrd_mj", "era5_wind_ms", "era5_swvl1",
    "modis_lst_day_c", "modis_lst_night_c", "modis_ndvi", "modis_evi",
]


def download_gee_geotiff(img: ee.Image, region: ee.Geometry, out_path: Path, scale: int = 1000) -> Path:
    """Download an ee.Image as a single multi-band GeoTIFF using getDownloadURL."""
    for attempt in range(5):
        try:
            url = img.getDownloadURL({
                "scale": scale,
                "crs": "EPSG:4326",
                "region": region,
                "format": "GEO_TIFF",
            })
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            content = r.content
            if content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(content)) as zf:
                    tifs = [n for n in zf.namelist() if n.endswith(".tif")]
                    out_path.write_bytes(zf.read(tifs[0]))
            else:
                out_path.write_bytes(content)
            return out_path
        except Exception as exc:
            if attempt == 4:
                raise
            wait = 3.0 * (2 ** attempt)
            print(f"  [RETRY {attempt+1}/5] GEE download ({str(exc)[:80]}), wait {wait:.0f}s...", flush=True)
            time.sleep(wait)
    return out_path


def build_static_stack(bd_geom: ee.Geometry) -> ee.Image:
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM").mosaic().setDefaultProjection("EPSG:4326", None, 1000).rename("dem_m")
    slope = ee.Terrain.slope(dem).rename("slope_deg")
    jrc = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    water_frac = jrc.gte(50).rename("water_frac_1km")
    land = ee.ImageCollection("MODIS/061/MCD12Q1").sort("system:time_start", False).first().select("LC_Type1")
    ocean = land.eq(17).And(dem.lte(1))
    dist_coast = ocean.fastDistanceTransform(1024).sqrt().multiply(ee.Image.pixelArea().sqrt()).divide(1000.0).rename("dist_coast_km")
    ll = ee.Image.pixelLonLat()
    bd_mask = ee.Image.constant(1).clip(bd_geom).rename("bd_mask")
    return ee.Image.cat([dem, slope, water_frac, dist_coast, ll.select("latitude").rename("lat"), ll.select("longitude").rename("lon"), bd_mask]).toFloat()


def mask_modis_lst(img: ee.Image, lst_band: str, qc_band: str) -> ee.Image:
    good = img.select(qc_band).bitwiseAnd(3).lte(1)
    return img.select(lst_band).updateMask(good).multiply(0.02).subtract(273.15)


def build_day_dynamic_stack(date_str: str) -> tuple[ee.Image, float, float]:
    bst_day = ee.Date(date_str)
    utc_start = bst_day.advance(-6, "hour")
    dc = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").filterDate(utc_start, utc_start.advance(24, "hour"))
    dc_mean = dc.select([
        "temperature_2m", "dewpoint_temperature_2m", "skin_temperature",
        "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1"
    ]).mean()

    era5_img = ee.Image.cat([
        dc_mean.select("temperature_2m").subtract(273.15).rename("era5_tmean_c"),
        dc.select("temperature_2m").max().subtract(273.15).rename("era5_tmax_c"),
        dc.select("temperature_2m").min().subtract(273.15).rename("era5_tmin_c"),
        dc_mean.select("dewpoint_temperature_2m").subtract(273.15).rename("era5_td_c"),
        dc_mean.select("skin_temperature").subtract(273.15).rename("era5_tskin_c"),
        dc.select("surface_solar_radiation_downwards_hourly").sum().divide(1e6).rename("era5_ssrd_mj"),
        dc_mean.select("u_component_of_wind_10m").hypot(dc_mean.select("v_component_of_wind_10m")).rename("era5_wind_ms"),
        dc_mean.select("volumetric_soil_water_layer_1").rename("era5_swvl1"),
    ])
    # Fill tiny coastal edge gaps from 18km neighborhood and bilinearly resample 9km ERA5 to 1km
    era5_img = era5_img.unmask(era5_img.focal_mean(18000, "circle", "meters")).resample("bilinear")

    # MODIS Terra+Aqua LST for that day
    t_col = ee.ImageCollection("MODIS/061/MOD11A1").filterDate(bst_day, bst_day.advance(1, "day"))
    a_col = ee.ImageCollection("MODIS/061/MYD11A1").filterDate(bst_day, bst_day.advance(1, "day"))

    lst_day = ee.ImageCollection([
        t_col.map(lambda i: mask_modis_lst(i, "LST_Day_1km", "QC_Day")).mosaic(),
        a_col.map(lambda i: mask_modis_lst(i, "LST_Day_1km", "QC_Day")).mosaic(),
    ]).mean().rename("modis_lst_day_c")

    lst_night = ee.ImageCollection([
        t_col.map(lambda i: mask_modis_lst(i, "LST_Night_1km", "QC_Night")).mosaic(),
        a_col.map(lambda i: mask_modis_lst(i, "LST_Night_1km", "QC_Night")).mosaic(),
    ]).mean().rename("modis_lst_night_c")

    # Nearest +/-16d MODIS NDVI/EVI
    ndvi_col = ee.ImageCollection("MODIS/061/MOD13A2").filterDate(bst_day.advance(-16, "day"), bst_day.advance(16, "day")).mean()
    ndvi = ndvi_col.select("NDVI").multiply(0.0001).rename("modis_ndvi")
    evi = ndvi_col.select("EVI").multiply(0.0001).rename("modis_evi")

    doy = pd.Timestamp(date_str).dayofyear
    doy_sin = float(np.sin(2.0 * np.pi * doy / 365.25))
    doy_cos = float(np.cos(2.0 * np.pi * doy / 365.25))

    return ee.Image.cat([era5_img, lst_day, lst_night, ndvi, evi]).toFloat(), doy_sin, doy_cos


def build_mam_climatology_stack(start_yr: int, end_yr: int) -> tuple[ee.Image, float, float]:
    """Build Pre-Monsoon (Mar-May) multi-year mean covariate stack at 1km."""
    era5_mam = (
        ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
        .filter(ee.Filter.calendarRange(start_yr, end_yr, "year"))
        .filter(ee.Filter.calendarRange(3, 5, "month"))
    )
    era5_mean = era5_mam.mean()
    era5_img = ee.Image.cat([
        era5_mean.select("temperature_2m").subtract(273.15).rename("era5_tmean_c"),
        era5_mean.select("temperature_2m_max").subtract(273.15).rename("era5_tmax_c"),
        era5_mean.select("temperature_2m_min").subtract(273.15).rename("era5_tmin_c"),
        era5_mean.select("dewpoint_temperature_2m").subtract(273.15).rename("era5_td_c"),
        era5_mean.select("skin_temperature").subtract(273.15).rename("era5_tskin_c"),
        era5_mean.select("surface_solar_radiation_downwards_sum").divide(1e6).rename("era5_ssrd_mj"),
        era5_mean.select("u_component_of_wind_10m").hypot(era5_mean.select("v_component_of_wind_10m")).rename("era5_wind_ms"),
        era5_mean.select("volumetric_soil_water_layer_1").rename("era5_swvl1"),
    ])
    era5_img = era5_img.unmask(era5_img.focal_mean(18000, "circle", "meters")).resample("bilinear")

    t_mam = ee.ImageCollection("MODIS/061/MOD11A1").filter(ee.Filter.calendarRange(start_yr, end_yr, "year")).filter(ee.Filter.calendarRange(3, 5, "month"))
    a_mam = ee.ImageCollection("MODIS/061/MYD11A1").filter(ee.Filter.calendarRange(start_yr, end_yr, "year")).filter(ee.Filter.calendarRange(3, 5, "month"))

    lst_day = ee.ImageCollection([
        t_mam.map(lambda i: mask_modis_lst(i, "LST_Day_1km", "QC_Day")).mean(),
        a_mam.map(lambda i: mask_modis_lst(i, "LST_Day_1km", "QC_Day")).mean(),
    ]).mean().rename("modis_lst_day_c")

    lst_night = ee.ImageCollection([
        t_mam.map(lambda i: mask_modis_lst(i, "LST_Night_1km", "QC_Night")).mean(),
        a_mam.map(lambda i: mask_modis_lst(i, "LST_Night_1km", "QC_Night")).mean(),
    ]).mean().rename("modis_lst_night_c")

    ndvi_mam = ee.ImageCollection("MODIS/061/MOD13A2").filter(ee.Filter.calendarRange(start_yr, end_yr, "year")).filter(ee.Filter.calendarRange(3, 5, "month")).mean()
    ndvi = ndvi_mam.select("NDVI").multiply(0.0001).rename("modis_ndvi")
    evi = ndvi_mam.select("EVI").multiply(0.0001).rename("modis_evi")

    # Mid-MAM DOY (~Apr 15, doy=105)
    doy_sin = float(np.sin(2.0 * np.pi * 105.0 / 365.25))
    doy_cos = float(np.cos(2.0 * np.pi * 105.0 / 365.25))
    return ee.Image.cat([era5_img, lst_day, lst_night, ndvi, evi]).toFloat(), doy_sin, doy_cos


def predict_grid(static_tif: Path, dyn_tif: Path, doy_sin: float, doy_cos: float, out_tif: Path) -> Path:
    with rasterio.open(static_tif) as src_s, rasterio.open(dyn_tif) as src_d:
        s_arr = src_s.read()
        d_arr = src_d.read()
        s_names = STATIC_BANDS
        d_names = DYN_BANDS
        profile = src_s.profile.copy()

    # Align shapes if minor 1px GEE export rounding occurs
    h = min(s_arr.shape[1], d_arr.shape[1])
    w = min(s_arr.shape[2], d_arr.shape[2])
    s_arr = s_arr[:, :h, :w]
    d_arr = d_arr[:, :h, :w]

    data = {}
    for i, name in enumerate(s_names):
        data[name] = s_arr[i].ravel()
    for i, name in enumerate(d_names):
        data[name] = d_arr[i].ravel()

    df_px = pd.DataFrame(data)
    # Clean GEE -inf / nodata sentinels in ERA5/static bands and fill tiny offshore islands via nearest valid neighbor
    era5_cols = [
        "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_td_c",
        "era5_tskin_c", "era5_ssrd_mj", "era5_wind_ms", "era5_swvl1",
    ]
    for c in era5_cols + ["dem_m", "slope_deg", "water_frac_1km", "dist_coast_km", "modis_ndvi", "modis_evi"]:
        arr_c = df_px[c].to_numpy(dtype=np.float64)
        bad = ~np.isfinite(arr_c) | (np.abs(arr_c) > 1e6)
        if bad.any():
            arr_c[bad] = np.nan
        grid_c = arr_c.reshape(h, w)
        if np.isnan(grid_c).any() and (~np.isnan(grid_c)).any() and c in era5_cols + ["modis_ndvi", "modis_evi"]:
            _, indices = distance_transform_edt(np.isnan(grid_c), return_indices=True)
            grid_c = grid_c[tuple(indices)]
        df_px[c] = grid_c.ravel()

    for c in ["modis_lst_day_c", "modis_lst_night_c"]:
        arr_c = df_px[c].to_numpy(dtype=np.float64)
        arr_c[~np.isfinite(arr_c) | (arr_c < -50) | (arr_c > 80)] = np.nan
        df_px[c] = arr_c

    valid = (df_px["bd_mask"] == 1) & df_px["era5_tmean_c"].notna() & df_px["dem_m"].notna()

    df_v = df_px.loc[valid].copy().reset_index(drop=True)
    df_v["era5_dewpoint_dep_c"] = np.maximum(0.0, df_v["era5_tmean_c"] - df_v["era5_td_c"])
    df_v["era5_dtr_c"] = df_v["era5_tmax_c"] - df_v["era5_tmin_c"]
    df_v["lst_clear_flag"] = (
        df_v["modis_lst_day_c"].notna().astype(int) + df_v["modis_lst_night_c"].notna().astype(int)
    )
    df_v["doy_sin"] = doy_sin
    df_v["doy_cos"] = doy_cos
    df_v = add_rfsp_anchors(df_v)

    # Stage 1
    m_day = lgb.Booster(model_file=str(MODELS_DIR / "stage1_lst_day_lgbm.txt"))
    m_night = lgb.Booster(model_file=str(MODELS_DIR / "stage1_lst_night_lgbm.txt"))
    recon_d = df_v["era5_tskin_c"].to_numpy() + m_day.predict(df_v[STAGE1_FEATURES])
    recon_n = df_v["era5_tskin_c"].to_numpy() + m_night.predict(df_v[STAGE1_FEATURES])
    df_v["lst_day_allweather_c"] = np.where(df_v["modis_lst_day_c"].notna(), df_v["modis_lst_day_c"], recon_d)
    df_v["lst_night_allweather_c"] = np.where(df_v["modis_lst_night_c"].notna(), df_v["modis_lst_night_c"], recon_n)
    df_v["lst_dtr_allweather_c"] = df_v["lst_day_allweather_c"] - df_v["lst_night_allweather_c"]

    # Stage 2 + 3
    q90_map = json.loads((MODELS_DIR / "conformal_q90.json").read_text(encoding="utf-8"))
    X2 = df_v[STAGE2_FEATURES]
    preds = {}
    pi90 = {}
    for key, base_c in [("tmean", "era5_tmean_c"), ("tmax", "era5_tmax_c"), ("tmin", "era5_tmin_c"), ("dewpointdep", "era5_dewpoint_dep_c")]:
        mlgb = lgb.Booster(model_file=str(MODELS_DIR / f"prod_{key}_lgbm.txt"))
        mcat = CatBoostRegressor()
        mcat.load_model(str(MODELS_DIR / f"prod_{key}_catboost.cbm"))
        p_lgb = mlgb.predict(X2)
        p_cat = mcat.predict(X2)
        preds[key] = df_v[base_c].to_numpy() + 0.5 * p_lgb + 0.5 * p_cat
        pi90[key] = q90_map[key] * np.maximum(np.abs(p_lgb - p_cat), 0.25)

    tmean = preds["tmean"]
    tmax = np.maximum(preds["tmax"], tmean)
    tmin = np.minimum(preds["tmin"], tmean)
    td = tmean - np.maximum(0.0, preds["dewpointdep"])
    rh = _qc.calc_rh_alduchov(tmean, td)
    tw = _qc.calc_tw_stull(tmean, rh)
    hi = _qc.calc_noaa_heat_index(tmax, rh)
    swbgt = _qc.calc_swbgt(tmax, td)

    band_arrays = [
        ("Tmean_C", tmean),
        ("Tmax_C", tmax),
        ("Tmin_C", tmin),
        ("Td_C", td),
        ("RH_pct", rh),
        ("Tw_Stull_C", tw),
        ("HI_NOAA_C", hi),
        ("sWBGT_C", swbgt),
        ("PI90_Tmax_C", pi90["tmax"]),
        ("LST_Day_AW_C", df_v["lst_day_allweather_c"].to_numpy()),
        ("LST_Night_AW_C", df_v["lst_night_allweather_c"].to_numpy()),
    ]

    profile.update(count=len(band_arrays), dtype="float32", nodata=-9999.0, compress="lzw", height=h, width=w)
    v_idx = valid.to_numpy()
    with rasterio.open(out_tif, "w", **profile) as dst:
        for b_i, (bname, vals) in enumerate(band_arrays, 1):
            grid = np.full(h * w, -9999.0, dtype=np.float32)
            grid[v_idx] = vals.astype(np.float32)
            dst.write(grid.reshape(h, w), b_i)
            dst.set_band_description(b_i, bname)

    print(f"Generated 1 km GeoTIFF -> {out_tif} (valid land pixels={int(v_idx.sum()):,})", flush=True)
    return out_tif


def main() -> None:
    ee.Initialize(project=GEE_PROJECT)
    bd_fc = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "Bangladesh"))
    bd_geom = bd_fc.geometry().simplify(1000)
    bd_bbox = ee.Geometry.Rectangle([88.0, 20.5, 92.75, 26.75])

    tmp_dir = INTERIM_DIR / "spatial_1km_inputs"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    static_tif = tmp_dir / "bd_static_1km.tif"
    if not static_tif.exists():
        print("Downloading 1 km Bangladesh static covariate raster from GEE...", flush=True)
        download_gee_geotiff(build_static_stack(bd_geom), bd_bbox, static_tif, scale=1000)

    # 1. Historic Heatwave Peak Days
    for d_str in tqdm(["2023-04-15", "2024-04-29"], desc="1km Heatwave Peak Grids", unit="day"):
        out_tif = OUT_DIR / f"BD_HumidHeat_1km_{d_str}.tif"
        if out_tif.exists():
            continue
        dyn_tif = tmp_dir / f"bd_dyn_{d_str}.tif"
        dyn_img, d_sin, d_cos = build_day_dynamic_stack(d_str)
        if not dyn_tif.exists():
            download_gee_geotiff(dyn_img, bd_bbox, dyn_tif, scale=1000)
        predict_grid(static_tif, dyn_tif, d_sin, d_cos, out_tif)

    # 2. Pre-Monsoon Decadal Climatologies
    clim_specs = [
        (2003, 2012, "BD_HumidHeat_1km_MAM_Climatology_2003_2012.tif"),
        (2015, 2024, "BD_HumidHeat_1km_MAM_Climatology_2015_2024.tif"),
    ]
    for y0, y1, fname in tqdm(clim_specs, desc="1km MAM Climatologies", unit="period"):
        out_tif = OUT_DIR / fname
        if out_tif.exists():
            continue
        dyn_tif = tmp_dir / f"bd_mam_{y0}_{y1}.tif"
        dyn_img, d_sin, d_cos = build_mam_climatology_stack(y0, y1)
        if not dyn_tif.exists():
            download_gee_geotiff(dyn_img, bd_bbox, dyn_tif, scale=1000)
        predict_grid(static_tif, dyn_tif, d_sin, d_cos, out_tif)

    # 3. Decadal Warming Delta GeoTIFF (2015-2024 minus 2003-2012)
    delta_tif = OUT_DIR / "BD_HumidHeat_1km_MAM_Warming_Delta.tif"
    if not delta_tif.exists():
        with rasterio.open(OUT_DIR / "BD_HumidHeat_1km_MAM_Climatology_2003_2012.tif") as s0, \
             rasterio.open(OUT_DIR / "BD_HumidHeat_1km_MAM_Climatology_2015_2024.tif") as s1:
            a0 = s0.read()
            a1 = s1.read()
            prof = s0.profile.copy()
            names = list(s0.descriptions)
        delta = np.where((a0 == -9999.0) | (a1 == -9999.0), -9999.0, a1 - a0).astype(np.float32)
        with rasterio.open(delta_tif, "w", **prof) as dst:
            dst.write(delta)
            for i, n in enumerate(names, 1):
                dst.set_band_description(i, f"Delta_{n}")
        print(f"Generated Decadal Warming Delta GeoTIFF -> {delta_tif}", flush=True)

    print("All 1 km spatial Bangladesh GeoTIFFs generated!", flush=True)


if __name__ == "__main__":
    main()
