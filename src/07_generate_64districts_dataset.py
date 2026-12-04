"""
07_generate_64districts_dataset.py
----------------------------------
Generates the final publication-ready BD-HumidHeat 64-District datasets (2003-2025)
using the trained Stage 1 (All-Weather LST) + Stage 2 (LightGBM+CatBoost Residual
Ensemble) + Stage 3 (Split Conformal 90% PI) + Stage 4 (Thermodynamic & Exposure Indices).

Outputs in data/processed/:
- BD_HumidHeat_64Districts_Daily_2003_2025.parquet  (~537,664 district-days)
- BD_HumidHeat_64Districts_Daily_2003_2025.csv
- BD_HumidHeat_64Districts_Monthly_2003_2025.csv
- BD_HumidHeat_64Districts_Annual_2003_2025.csv
- BD_HumidHeat_National_Annual_2003_2025.csv (Population-weighted national trends)
"""

from __future__ import annotations

import json
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import lightgbm as lgb
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from tqdm import tqdm

from rfsp_utils import add_rfsp_anchors

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
DIST_GEE_DIR = INTERIM_DIR / "gee_64districts"
MODELS_DIR = INTERIM_DIR / "models"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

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


def load_yearly(pattern: str, desc: str) -> pd.DataFrame:
    files = sorted(DIST_GEE_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {DIST_GEE_DIR}")
    dfs = [pd.read_parquet(f) for f in tqdm(files, desc=desc, unit="yr")]
    df = pd.concat(dfs, ignore_index=True)
    df["ADM2_CODE"] = df["ADM2_CODE"].astype(int)
    df["date_bst"] = pd.to_datetime(df["date_bst"])
    return df


def calc_apparent_temp_steadman(t_c: np.ndarray, td_c: np.ndarray, wind_ms: np.ndarray) -> np.ndarray:
    """Steadman (1984) outdoor shaded Apparent Temperature (C)."""
    e_hpa = 6.1094 * np.exp((17.625 * td_c) / (243.04 + td_c))
    return t_c + 0.33 * e_hpa - 0.70 * np.clip(wind_ms, 0.0, 25.0) - 4.00


def flag_heatwave_runs(cond: pd.Series, min_days: int = 3) -> np.ndarray:
    """Flag days belonging to >= min_days consecutive runs where cond is True."""
    arr = cond.fillna(False).to_numpy(dtype=bool)
    out = np.zeros(len(arr), dtype=np.int8)
    i = 0
    n = len(arr)
    while i < n:
        if arr[i]:
            j = i
            while j < n and arr[j]:
                j += 1
            if (j - i) >= min_days:
                out[i:j] = 1
            i = j
        else:
            i += 1
    return out


def main() -> None:
    print("Loading 64-district GEE covariates (2003-2025)...", flush=True)
    static = pd.read_csv(DIST_GEE_DIR / "bd_64districts_static.csv")
    static["ADM2_CODE"] = static["ADM2_CODE"].astype(int)

    era5 = load_yearly("dist_era5_bst_*.parquet", "Load 64-Dist ERA5")
    era5_cols = [
        "ADM2_CODE", "date_bst",
        "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_td_c",
        "era5_tskin_c", "era5_ssrd_mj", "era5_wind_ms", "era5_swvl1",
    ]
    era5 = era5[[c for c in era5_cols if c in era5.columns]].drop_duplicates(["ADM2_CODE", "date_bst"])

    lst = load_yearly("dist_modis_lst_*.parquet", "Load 64-Dist LST").drop_duplicates(["ADM2_CODE", "date_bst"])
    ndvi = load_yearly("dist_modis_ndvi_*.parquet", "Load 64-Dist NDVI").drop_duplicates(["ADM2_CODE", "date_bst"])

    print("Interpolating 16-day MODIS NDVI/EVI to daily per district...", flush=True)
    base_grid = era5[["ADM2_CODE", "date_bst"]].drop_duplicates().sort_values(["ADM2_CODE", "date_bst"])
    ndvi_daily = base_grid.merge(ndvi, on=["ADM2_CODE", "date_bst"], how="left")
    ndvi_daily["modis_ndvi"] = ndvi_daily.groupby("ADM2_CODE")["modis_ndvi"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )
    ndvi_daily["modis_evi"] = ndvi_daily.groupby("ADM2_CODE")["modis_evi"].transform(
        lambda s: s.interpolate(method="linear", limit_direction="both")
    )

    df = (
        era5.merge(static, on="ADM2_CODE", how="left")
        .merge(lst, on=["ADM2_CODE", "date_bst"], how="left")
        .merge(ndvi_daily, on=["ADM2_CODE", "date_bst"], how="left")
        .sort_values(["ADM2_CODE", "date_bst"])
        .reset_index(drop=True)
    )

    # Derived input features matching training schema (force float64 for clean LightGBM/CatBoost dtypes)
    for num_c in [
        "era5_tmean_c", "era5_tmax_c", "era5_tmin_c", "era5_td_c",
        "era5_tskin_c", "era5_ssrd_mj", "era5_wind_ms", "era5_swvl1",
        "terra_lst_day_c", "terra_lst_night_c", "aqua_lst_day_c", "aqua_lst_night_c",
        "modis_ndvi", "modis_evi", "dem_m", "slope_deg", "water_frac_1km", "dist_coast_km",
    ]:
        df[num_c] = pd.to_numeric(df[num_c], errors="coerce").astype(np.float64)

    df["era5_dewpoint_dep_c"] = np.maximum(0.0, df["era5_tmean_c"] - df["era5_td_c"])
    df["era5_dtr_c"] = df["era5_tmax_c"] - df["era5_tmin_c"]
    df["modis_lst_day_c"] = df[["terra_lst_day_c", "aqua_lst_day_c"]].mean(axis=1).astype(np.float64)
    df["modis_lst_night_c"] = df[["terra_lst_night_c", "aqua_lst_night_c"]].mean(axis=1).astype(np.float64)
    df["lst_clear_flag"] = (
        df["modis_lst_day_c"].notna().astype(int) + df["modis_lst_night_c"].notna().astype(int)
    )
    doy = df["date_bst"].dt.dayofyear
    df["year"] = df["date_bst"].dt.year
    df["month"] = df["date_bst"].dt.month
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    df = add_rfsp_anchors(df)

    # Stage 1: All-Weather LST Gap-Filling
    print(f"Running Stage 1 All-Weather LST Gap-Filling on {len(df):,} district-days...", flush=True)
    m_day = lgb.Booster(model_file=str(MODELS_DIR / "stage1_lst_day_lgbm.txt"))
    m_night = lgb.Booster(model_file=str(MODELS_DIR / "stage1_lst_night_lgbm.txt"))
    X1 = df[STAGE1_FEATURES]
    recon_day = df["era5_tskin_c"].to_numpy() + m_day.predict(X1)
    recon_night = df["era5_tskin_c"].to_numpy() + m_night.predict(X1)
    df["lst_day_allweather_c"] = np.where(df["modis_lst_day_c"].notna(), df["modis_lst_day_c"], recon_day)
    df["lst_night_allweather_c"] = np.where(df["modis_lst_night_c"].notna(), df["modis_lst_night_c"], recon_night)
    df["lst_dtr_allweather_c"] = df["lst_day_allweather_c"] - df["lst_night_allweather_c"]

    # Stage 2 + Stage 3: Residual Ensemble Inference + Split Conformal 90% PI
    print("Running Stage 2+3 Production Ensemble & Conformal PI_90 Inference...", flush=True)
    q90_map = json.loads((MODELS_DIR / "conformal_q90.json").read_text(encoding="utf-8"))
    X2 = df[STAGE2_FEATURES]

    preds = {}
    pi90 = {}
    for key, base_col in tqdm(
        [("tmean", "era5_tmean_c"), ("tmax", "era5_tmax_c"), ("tmin", "era5_tmin_c"), ("dewpointdep", "era5_dewpoint_dep_c")],
        desc="Stage 2+3 Inference",
        unit="var",
    ):
        mlgb = lgb.Booster(model_file=str(MODELS_DIR / f"prod_{key}_lgbm.txt"))
        mcat = CatBoostRegressor()
        mcat.load_model(str(MODELS_DIR / f"prod_{key}_catboost.cbm"))

        p_lgb = mlgb.predict(X2)
        p_cat = mcat.predict(X2)
        p_res = 0.5 * p_lgb + 0.5 * p_cat
        spread = np.maximum(np.abs(p_lgb - p_cat), 0.25)

        preds[key] = df[base_col].to_numpy() + p_res
        pi90[key] = q90_map[key] * spread

    # Physical constraint enforcement
    tmean = preds["tmean"]
    tmax = np.maximum(preds["tmax"], tmean)
    tmin = np.minimum(preds["tmin"], tmean)
    ddep = np.maximum(0.0, preds["dewpointdep"])
    td = tmean - ddep

    rh = _qc.calc_rh_alduchov(tmean, td)
    tw = _qc.calc_tw_stull(tmean, rh)
    hi = _qc.calc_noaa_heat_index(tmax, rh)
    swbgt = _qc.calc_swbgt(tmax, td)
    at = calc_apparent_temp_steadman(tmean, td, df["era5_wind_ms"].to_numpy())

    out = pd.DataFrame({
        "division": df["ADM1_NAME"],
        "district": df["ADM2_NAME"],
        "adm2_code": df["ADM2_CODE"],
        "lat": df["lat"].round(4),
        "lon": df["lon"].round(4),
        "pop_2020": df["pop_2020"].round(0).astype("Int64"),
        "date_bst": df["date_bst"].dt.strftime("%Y-%m-%d"),
        "year": df["year"],
        "month": df["month"],
        "tmean_c": np.round(tmean, 2),
        "tmax_c": np.round(tmax, 2),
        "tmin_c": np.round(tmin, 2),
        "td_c": np.round(td, 2),
        "rh_pct": np.round(rh, 2),
        "tw_stull_c": np.round(tw, 2),
        "hi_noaa_c": np.round(hi, 2),
        "swbgt_c": np.round(swbgt, 2),
        "apparent_temp_c": np.round(at, 2),
        "lst_day_allweather_c": np.round(df["lst_day_allweather_c"], 2),
        "lst_night_allweather_c": np.round(df["lst_night_allweather_c"], 2),
        "cdd_24": np.round(np.maximum(0.0, tmean - 24.0), 2),
        "cdd_26": np.round(np.maximum(0.0, tmean - 26.0), 2),
        "tropical_night_25c": (tmin >= 25.0).astype(np.int8),
        "severe_tw_28c": (tw >= 28.0).astype(np.int8),
        "pi90_tmean_c": np.round(pi90["tmean"], 2),
        "pi90_tmax_c": np.round(pi90["tmax"], 2),
        "pi90_tmin_c": np.round(pi90["tmin"], 2),
        "pi90_td_c": np.round(pi90["dewpointdep"], 2),
        "qa_lst_clear_flag": df["lst_clear_flag"].astype(np.int8),
    })

    # Heatwave flags (>= 3 consecutive days with Tmax >= 36C [BMD mild heatwave] or Tw >= 28C)
    print("Computing multi-day heatwave run flags per district...", flush=True)
    out["heatwave_tmax36_3d"] = (
        out.groupby("adm2_code")["tmax_c"].transform(lambda s: flag_heatwave_runs(s >= 36.0, 3))
    )
    out["heatwave_tw28_3d"] = (
        out.groupby("adm2_code")["tw_stull_c"].transform(lambda s: flag_heatwave_runs(s >= 28.0, 3))
    )

    # Save Daily
    daily_pq = PROC_DIR / "BD_HumidHeat_64Districts_Daily_2003_2025.parquet"
    daily_csv = PROC_DIR / "BD_HumidHeat_64Districts_Daily_2003_2025.csv"
    out.to_parquet(daily_pq, index=False)
    out.to_csv(daily_csv, index=False)
    print(f"Saved Daily Dataset ({len(out):,} rows) -> {daily_pq}", flush=True)

    # Save Monthly
    monthly = out.groupby(["division", "district", "adm2_code", "year", "month"], as_index=False).agg(
        pop_2020=("pop_2020", "first"),
        tmean_c=("tmean_c", "mean"),
        tmax_c=("tmax_c", "mean"),
        tmax_max_c=("tmax_c", "max"),
        tmin_c=("tmin_c", "mean"),
        td_c=("td_c", "mean"),
        rh_pct=("rh_pct", "mean"),
        tw_mean_c=("tw_stull_c", "mean"),
        tw_max_c=("tw_stull_c", "max"),
        hi_mean_c=("hi_noaa_c", "mean"),
        swbgt_mean_c=("swbgt_c", "mean"),
        cdd_24_sum=("cdd_24", "sum"),
        cdd_26_sum=("cdd_26", "sum"),
        tropical_nights=("tropical_night_25c", "sum"),
        severe_tw28_days=("severe_tw_28c", "sum"),
        heatwave_tmax36_days=("heatwave_tmax36_3d", "sum"),
        heatwave_tw28_days=("heatwave_tw28_3d", "sum"),
        pi90_tmax_mean_c=("pi90_tmax_c", "mean"),
    )
    monthly.to_csv(PROC_DIR / "BD_HumidHeat_64Districts_Monthly_2003_2025.csv", index=False)

    # Save Annual District
    annual = out.groupby(["division", "district", "adm2_code", "year"], as_index=False).agg(
        pop_2020=("pop_2020", "first"),
        tmean_c=("tmean_c", "mean"),
        tmax_mean_c=("tmax_c", "mean"),
        tmax_p95_c=("tmax_c", lambda s: np.percentile(s, 95)),
        tmin_mean_c=("tmin_c", "mean"),
        tw_mean_c=("tw_stull_c", "mean"),
        tw_p95_c=("tw_stull_c", lambda s: np.percentile(s, 95)),
        tw_max_c=("tw_stull_c", "max"),
        hi_p95_c=("hi_noaa_c", lambda s: np.percentile(s, 95)),
        cdd_24_sum=("cdd_24", "sum"),
        cdd_26_sum=("cdd_26", "sum"),
        tropical_nights=("tropical_night_25c", "sum"),
        severe_tw28_days=("severe_tw_28c", "sum"),
        heatwave_tmax36_days=("heatwave_tmax36_3d", "sum"),
        heatwave_tw28_days=("heatwave_tw28_3d", "sum"),
    )
    annual["person_days_hw_tmax36_M"] = (annual["pop_2020"].astype(float) * annual["heatwave_tmax36_days"]) / 1e6
    annual["person_days_tw28_M"] = (annual["pop_2020"].astype(float) * annual["severe_tw28_days"]) / 1e6
    annual.to_csv(PROC_DIR / "BD_HumidHeat_64Districts_Annual_2003_2025.csv", index=False)

    # Population-Weighted National Annual Summary
    def wavg(g, col):
        w = g["pop_2020"].astype(float).fillna(0.0)
        return float(np.average(g[col], weights=w)) if w.sum() > 0 else float(g[col].mean())

    nat_rows = []
    for yr, g in annual.groupby("year"):
        nat_rows.append({
            "year": int(yr),
            "pop_w_tmean_c": round(wavg(g, "tmean_c"), 3),
            "pop_w_tmax_mean_c": round(wavg(g, "tmax_mean_c"), 3),
            "pop_w_tw_p95_c": round(wavg(g, "tw_p95_c"), 3),
            "pop_w_cdd26_sum": round(wavg(g, "cdd_26_sum"), 1),
            "pop_w_tropical_nights": round(wavg(g, "tropical_nights"), 1),
            "pop_w_hw_tmax36_days": round(wavg(g, "heatwave_tmax36_days"), 1),
            "pop_w_severe_tw28_days": round(wavg(g, "severe_tw28_days"), 1),
            "total_person_days_hw_tmax36_M": round(float(g["person_days_hw_tmax36_M"].sum()), 1),
            "total_person_days_tw28_M": round(float(g["person_days_tw28_M"].sum()), 1),
        })
    nat_df = pd.DataFrame(nat_rows)
    nat_df.to_csv(PROC_DIR / "BD_HumidHeat_National_Annual_2003_2025.csv", index=False)

    print("\n=== NATIONAL POPULATION-WEIGHTED ANNUAL SUMMARY (Last 10 Years) ===", flush=True)
    print(nat_df.tail(10).to_string(index=False), flush=True)
    print("\nAll BD-HumidHeat 64-District publication datasets generated successfully!", flush=True)


if __name__ == "__main__":
    main()
