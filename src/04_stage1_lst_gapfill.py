"""
04_stage1_lst_gapfill.py
------------------------
Stage 1 of BD-HumidHeat: All-Weather 1 km LST Cloud Gap-Filling.

Predicts local MODIS LST anomaly (MODIS_LST - ERA5_Tskin) using LightGBM under
strict Leave-One-Station-Out (LOSO) Spatial CV so out-of-fold gap-filled LST
has zero spatial leakage into Stage 2.

Outputs:
- data/interim/bd_station_stage1_allweather.parquet
- data/interim/models/stage1_lst_day_lgbm.txt
- data/interim/models/stage1_lst_night_lgbm.txt
- data/processed/validation/stage1_lst_validation.csv
"""

from __future__ import annotations

from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from tqdm import tqdm

from rfsp_utils import RFSP_COLS

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
MODELS_DIR = INTERIM_DIR / "models"
VAL_DIR = ROOT / "data" / "processed" / "validation"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

STAGE1_FEATURES = [
    "era5_tskin_c",
    "era5_tmean_c",
    "era5_tmax_c",
    "era5_tmin_c",
    "era5_td_c",
    "era5_dewpoint_dep_c",
    "era5_dtr_c",
    "era5_ssrd_mj",
    "era5_wind_ms",
    "era5_swvl1",
    "modis_ndvi",
    "modis_evi",
    "dem_m",
    "slope_deg",
    "water_frac_1km",
    "dist_coast_km",
    *RFSP_COLS,
    "doy_sin",
    "doy_cos",
]

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 40,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 500,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def run_loso_lst(df: pd.DataFrame, target_col: str, raw_lst_col: str, label: str) -> tuple[np.ndarray, dict, lgb.LGBMRegressor]:
    valid_mask = df[target_col].notna()
    stations = sorted(df.loc[valid_mask, "station_id"].unique())
    oof_anom = np.full(len(df), np.nan, dtype=np.float64)

    pbar = tqdm(stations, desc=f"Stage1 LOSO ({label})", unit="st")
    for st_id in pbar:
        tr_idx = valid_mask & (df["station_id"] != st_id)
        te_idx = df["station_id"] == st_id

        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(df.loc[tr_idx, STAGE1_FEATURES], df.loc[tr_idx, target_col])
        oof_anom[te_idx] = model.predict(df.loc[te_idx, STAGE1_FEATURES])

    # Evaluate on clear-sky pixels
    y_true = df.loc[valid_mask, raw_lst_col].to_numpy()
    y_pred = (df.loc[valid_mask, "era5_tskin_c"] + oof_anom[valid_mask]).to_numpy()
    y_base = df.loc[valid_mask, "era5_tskin_c"].to_numpy()

    metrics = {
        "target": label,
        "n_clear": int(valid_mask.sum()),
        "clear_pct": round(float(valid_mask.mean() * 100), 2),
        "era5_tskin_rmse": round(float(root_mean_squared_error(y_true, y_base)), 3),
        "era5_tskin_bias": round(float(np.mean(y_base - y_true)), 3),
        "loso_rmse": round(float(root_mean_squared_error(y_true, y_pred)), 3),
        "loso_mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "loso_r2": round(float(r2_score(y_true, y_pred)), 4),
        "loso_bias": round(float(np.mean(y_pred - y_true)), 3),
    }

    # Train final full production model on all clear-sky rows
    full_model = lgb.LGBMRegressor(**LGBM_PARAMS)
    full_model.fit(df.loc[valid_mask, STAGE1_FEATURES], df.loc[valid_mask, target_col])

    # For any station with 0 clear-sky rows (if any), fill via full_model
    still_nan = np.isnan(oof_anom)
    if still_nan.any():
        oof_anom[still_nan] = full_model.predict(df.loc[still_nan, STAGE1_FEATURES])

    recon_lst = df["era5_tskin_c"].to_numpy() + oof_anom
    return recon_lst, metrics, full_model


def main() -> None:
    print("Loading unified station-GEE ML dataset...", flush=True)
    df = pd.read_parquet(INTERIM_DIR / "bd_station_ml_dataset.parquet")

    # Log any stations outside ERA5-Land 9km land mask
    missing_era5 = df[df["era5_tskin_c"].isna()]["station_name"].value_counts()
    if len(missing_era5) > 0:
        print(f"\nNote: {len(missing_era5)} coastal/island station(s) outside ERA5-Land 9km land mask (excluded from land-grid training):", flush=True)
        for sname, cnt in missing_era5.items():
            print(f"  - {sname}: {cnt:,} rows", flush=True)

    df = df[df["era5_tskin_c"].notna()].reset_index(drop=True)
    print(f"\nRunning Stage 1 All-Weather LST Gap-Filling on {len(df):,} station-days ({df['station_id'].nunique()} stations)...", flush=True)

    day_recon, m_day, mod_day = run_loso_lst(df, "modis_lst_day_anom_c", "modis_lst_day_c", "LST_Day_1km")
    night_recon, m_night, mod_night = run_loso_lst(df, "modis_lst_night_anom_c", "modis_lst_night_c", "LST_Night_1km")

    df["lst_day_recon_c"] = day_recon
    df["lst_night_recon_c"] = night_recon
    df["lst_day_allweather_c"] = np.where(df["modis_lst_day_c"].notna(), df["modis_lst_day_c"], day_recon)
    df["lst_night_allweather_c"] = np.where(df["modis_lst_night_c"].notna(), df["modis_lst_night_c"], night_recon)
    df["lst_dtr_allweather_c"] = df["lst_day_allweather_c"] - df["lst_night_allweather_c"]

    # Save models & data
    mod_day.booster_.save_model(str(MODELS_DIR / "stage1_lst_day_lgbm.txt"))
    mod_night.booster_.save_model(str(MODELS_DIR / "stage1_lst_night_lgbm.txt"))

    out_parquet = INTERIM_DIR / "bd_station_stage1_allweather.parquet"
    df.to_parquet(out_parquet, index=False)

    val_df = pd.DataFrame([m_day, m_night])
    val_df.to_csv(VAL_DIR / "stage1_lst_validation.csv", index=False)

    print("\nStage 1 All-Weather LST LOSO Spatial Validation Summary:", flush=True)
    print(val_df.to_string(index=False), flush=True)
    print(f"\nSaved Stage 1 dataset -> {out_parquet}", flush=True)


if __name__ == "__main__":
    main()
