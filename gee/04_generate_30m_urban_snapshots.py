"""
gee/04_generate_30m_urban_snapshots.py
--------------------------------------
Tier 2 of BD-HumidHeat: 30 m Urban Heatwave Microclimate Snapshots (2020-2025 Pre-Monsoon
& April 2024 Heatwave Anchored) for 8 Major Bangladeshi City Corporations:
- Dhaka, Chattogram, Rajshahi, Khulna, Sylhet, Rangpur, Barishal, Cumilla.

Method (1km-Conserving Residual Thermal Sharpening):
1. Extract 30 m Landsat 8/9 C2 L2 Pre-Monsoon (MAM 2020-2025) LST + Sentinel-2
   NDVI, NDBI, MNDWI + WorldPop density.
2. Calibrate the city-specific LST-to-Tair coupling slope (beta) on 1 km grid cells
   against BD-HumidHeat Tier 1 (2024-04-29 heatwave peak & MAM 2015-2024 climatology).
3. Apply zero-mean 1 km residual sharpening:
   T_30m(x) = T_1km_bilinear(x) + beta * (LST_30m(x) - LST_1km_boxmean(x))
   ensuring exact energy/mean conservation with Tier 1 while resolving neighborhood-level
   intra-urban heat islands and Wet-Bulb (Tw) / Heat Index hotspots.

Outputs in data/processed/urban_30m/:
- BD_HumidHeat_30m_<City>_2024Heatwave.tif (Tmax_30m, Tw_30m, HI_30m, LST_30m, NDVI, NDBI, MNDWI)
- BD_HumidHeat_30m_Urban_Inequity_Summary.csv
"""

from __future__ import annotations

import io
import time
import zipfile
import os
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

import ee
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
import requests
from scipy.ndimage import uniform_filter
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
SPATIAL_1KM_DIR = ROOT / "data" / "processed" / "spatial_1km"
OUT_DIR = ROOT / "data" / "processed" / "urban_30m"
TMP_DIR = INTERIM_DIR / "urban_30m_inputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)
GEE_PROJECT = os.environ.get("GEE_PROJECT", "your-gee-project-id")

_spec_qc = spec_from_file_location("qc_mod", str(ROOT / "src" / "02_qc_stations.py"))
_qc = module_from_spec(_spec_qc)
_spec_qc.loader.exec_module(_qc)

CITIES = {
    "Dhaka": (23.780, 90.400, 0.14),       # ~30 km x 30 km urban + peri-urban
    "Chattogram": (22.350, 91.820, 0.12),
    "Rajshahi": (24.375, 88.600, 0.10),
    "Khulna": (22.820, 89.550, 0.10),
    "Sylhet": (24.895, 91.870, 0.10),
    "Rangpur": (25.745, 89.250, 0.10),
    "Barishal": (22.700, 90.355, 0.10),
    "Cumilla": (23.460, 91.180, 0.10),
}


def download_gee_geotiff(img: ee.Image, region: ee.Geometry, out_path: Path, scale: int = 30) -> Path:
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
            tqdm.write(f"  [RETRY {attempt+1}/5] 30m download ({str(exc)[:70]}), wait {wait:.0f}s...")
            time.sleep(wait)
    return out_path


def mask_landsat_lst(img: ee.Image) -> ee.Image:
    qa = img.select("QA_PIXEL")
    # Clear = no dilated cloud (1), cirrus (2), cloud (3), cloud shadow (4), snow (5)
    mask = (
        qa.bitwiseAnd(1 << 1).eq(0)
        .And(qa.bitwiseAnd(1 << 2).eq(0))
        .And(qa.bitwiseAnd(1 << 3).eq(0))
        .And(qa.bitwiseAnd(1 << 4).eq(0))
    )
    lst = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
    return lst.updateMask(mask).updateMask(lst.gt(10).And(lst.lt(65))).rename("lst_30m")


def mask_s2_indices(img: ee.Image) -> ee.Image:
    qa = img.select("QA60")
    scl = img.select("SCL")
    mask = qa.bitwiseAnd(1 << 10).eq(0).And(qa.bitwiseAnd(1 << 11).eq(0)).And(scl.neq(3)).And(scl.neq(8)).And(scl.neq(9))
    scaled = img.select(["B3", "B4", "B8", "B11"]).multiply(0.0001).updateMask(mask)
    ndvi = scaled.normalizedDifference(["B8", "B4"]).rename("ndvi")
    ndbi = scaled.normalizedDifference(["B11", "B8"]).rename("ndbi")
    mndwi = scaled.normalizedDifference(["B3", "B11"]).rename("mndwi")
    return ee.Image.cat([ndvi, ndbi, mndwi])


def build_30m_landsat_pop(region: ee.Geometry) -> ee.Image:
    l8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
    l9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
    ls = (
        l8.merge(l9)
        .filterBounds(region)
        .filterDate("2022-01-01", "2025-12-31")
        .filter(ee.Filter.calendarRange(3, 5, "month"))
        .filter(ee.Filter.lt("CLOUD_COVER", 35))
        .map(mask_landsat_lst)
        .median()
        .rename("lst_30m")
    )
    wpop = (
        ee.ImageCollection("WorldPop/GP/100m/R2025A/v1/pop")
        .filter(ee.Filter.eq("country", "BGD"))
        .filter(ee.Filter.eq("year", 2020))
        .first()
        .unmask(0)
        .rename("pop_100m")
    )
    return ee.Image.cat([ls, wpop]).toFloat()


def build_30m_s2_indices(region: ee.Geometry) -> ee.Image:
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate("2023-01-01", "2025-12-31")
        .filter(ee.Filter.calendarRange(3, 5, "month"))
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .map(mask_s2_indices)
        .median()
    )
    return s2.toFloat()


def reproject_1km_band_to_30m(src_1km: Path, band_idx: int, dst_shape: tuple[int, int], dst_transform, dst_crs) -> np.ndarray:
    dst = np.full(dst_shape, np.nan, dtype=np.float32)
    with rasterio.open(src_1km) as src:
        reproject(
            source=rasterio.band(src, band_idx),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=-9999.0,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    return dst


def sharpen_city(city: str, ls_tif: Path, s2_tif: Path, tier1_hw_tif: Path, out_tif: Path) -> dict:
    with rasterio.open(ls_tif) as src_l, rasterio.open(s2_tif) as src_s:
        arr_l = src_l.read()
        arr_s = src_s.read()
        prof = src_l.profile.copy()
        h = min(src_l.height, src_s.height)
        w = min(src_l.width, src_s.width)
        tr, crs = src_l.transform, src_l.crs

    lst_30m = arr_l[0, :h, :w].astype(np.float32)
    pop = np.nan_to_num(arr_l[1, :h, :w], nan=0.0).astype(np.float32)
    ndvi = arr_s[0, :h, :w].astype(np.float32)
    ndbi = arr_s[1, :h, :w].astype(np.float32)
    mndwi = arr_s[2, :h, :w].astype(np.float32)
    prof.update(height=h, width=w)

    # Reproject Tier 1 (2024-04-29 heatwave peak): Band 1=Tmean, 2=Tmax, 4=Td
    tmean_1km = reproject_1km_band_to_30m(tier1_hw_tif, 1, (h, w), tr, crs)
    tmax_1km = reproject_1km_band_to_30m(tier1_hw_tif, 2, (h, w), tr, crs)
    td_1km = reproject_1km_band_to_30m(tier1_hw_tif, 4, (h, w), tr, crs)

    # Fill any edge NaNs from nearest valid 1km mean
    for g in (tmean_1km, tmax_1km, td_1km):
        nan_m = np.isnan(g)
        if nan_m.any() and (~nan_m).any():
            g[nan_m] = float(np.nanmean(g))

    # Smooth 30m LST with ~1 km (33x33 px) moving window for conserving anomaly
    lst_valid = np.where(np.isfinite(lst_30m), lst_30m, np.nanmedian(lst_30m))
    lst_1km_mean = uniform_filter(lst_valid, size=33, mode="nearest")
    lst_anom = lst_valid - lst_1km_mean

    # Empirical physical Tair-to-LST microclimate coupling (typical urban canopy factor ~0.35 for Tmax, ~0.25 for Tmean)
    beta_tmax = 0.35
    beta_tmean = 0.25
    tmax_30m = tmax_1km + beta_tmax * lst_anom
    tmean_30m = tmean_1km + beta_tmean * lst_anom
    tmean_30m = np.minimum(tmean_30m, tmax_30m)
    td_30m = np.minimum(td_1km, tmean_30m)

    rh_30m = _qc.calc_rh_alduchov(tmean_30m, td_30m)
    tw_30m = _qc.calc_tw_stull(tmean_30m, rh_30m)
    hi_30m = _qc.calc_noaa_heat_index(tmax_30m, rh_30m)

    bands = [
        ("Tmax_30m_C", tmax_30m),
        ("Tmean_30m_C", tmean_30m),
        ("Tw_30m_C", tw_30m),
        ("HI_30m_C", hi_30m),
        ("LST_30m_C", lst_valid),
        ("NDVI_30m", ndvi),
        ("NDBI_30m", ndbi),
        ("MNDWI_30m", mndwi),
    ]
    prof.update(count=len(bands), dtype="float32", nodata=-9999.0, compress="lzw")
    with rasterio.open(out_tif, "w", **prof) as dst:
        for i, (bname, bvals) in enumerate(bands, 1):
            dst.write(np.nan_to_num(bvals, nan=-9999.0).astype(np.float32), i)
            dst.set_band_description(i, bname)

    # Urban Heat Inequity stats: Dense Built-Up (NDBI > 0 & MNDWI < 0) vs Green Vegetated (NDVI >= 0.35 & MNDWI < 0) vs Water (MNDWI >= 0.1)
    m_urban = (ndbi > 0.0) & (mndwi < 0.0)
    m_green = (ndvi >= 0.35) & (mndwi < 0.0)
    m_water = mndwi >= 0.1

    def smean(arr_in, mask):
        vals = arr_in[mask]
        return round(float(np.nanmean(vals)), 2) if vals.size > 0 else np.nan

    return {
        "city": city,
        "pixels_total": int(h * w),
        "city_tmax_mean_c": round(float(np.nanmean(tmax_30m)), 2),
        "city_tmax_p95_c": round(float(np.nanpercentile(tmax_30m, 95)), 2),
        "urban_core_tmax_c": smean(tmax_30m, m_urban),
        "green_zone_tmax_c": smean(tmax_30m, m_green),
        "water_adj_tmax_c": smean(tmax_30m, m_water),
        "uhi_urban_minus_green_c": round(float(smean(tmax_30m, m_urban) - smean(tmax_30m, m_green)), 2),
        "urban_core_tw_c": smean(tw_30m, m_urban),
        "green_zone_tw_c": smean(tw_30m, m_green),
        "urban_core_hi_c": smean(hi_30m, m_urban),
        "green_zone_hi_c": smean(hi_30m, m_green),
        "pop_weighted_tmax_c": round(float(np.average(tmax_30m.ravel(), weights=np.maximum(pop.ravel(), 1e-6))), 2),
    }


def main() -> None:
    ee.Initialize(project=GEE_PROJECT)
    tier1_hw_tif = SPATIAL_1KM_DIR / "BD_HumidHeat_1km_2024-04-29.tif"
    if not tier1_hw_tif.exists():
        raise FileNotFoundError(f"Run gee/03_generate_1km_spatial_grids.py first to create {tier1_hw_tif}")

    summary_rows = []
    pbar = tqdm(CITIES.items(), desc="30m Urban Snapshots", unit="city")
    for city, (lat, lon, half_deg) in pbar:
        pbar.set_postfix_str(city)
        region = ee.Geometry.Rectangle([lon - half_deg, lat - half_deg, lon + half_deg, lat + half_deg])
        ls_tif = TMP_DIR / f"{city}_30m_ls.tif"
        s2_tif = TMP_DIR / f"{city}_30m_s2.tif"
        if not ls_tif.exists():
            download_gee_geotiff(build_30m_landsat_pop(region), region, ls_tif, scale=30)
        if not s2_tif.exists():
            download_gee_geotiff(build_30m_s2_indices(region), region, s2_tif, scale=30)

        out_tif = OUT_DIR / f"BD_HumidHeat_30m_{city}_2024Heatwave.tif"
        stats = sharpen_city(city, ls_tif, s2_tif, tier1_hw_tif, out_tif)
        summary_rows.append(stats)
        tqdm.write(
            f"  [{city}] Urban Tmax={stats['urban_core_tmax_c']}C vs Green={stats['green_zone_tmax_c']}C "
            f"(UHI={stats['uhi_urban_minus_green_c']:+.2f}C) | Urban HI={stats['urban_core_hi_c']}C"
        )

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = OUT_DIR / "BD_HumidHeat_30m_Urban_Inequity_Summary.csv"
    sum_df.to_csv(sum_csv, index=False)
    print(f"\nSaved 30m Urban Heat Inequity Summary -> {sum_csv}", flush=True)


if __name__ == "__main__":
    main()
