"""
06_train_production_models.py
-----------------------------
1. Runs the independent 2003-2013 Historical Hindcast test (trained strictly on 2014-2025,
   tested blind on 2003-2013 Dhaka & Chattogram stations).
2. Trains and saves the final production Stage 2 LightGBM + CatBoost ensemble models on
   all 92,566 QC-validated Bangladesh station-days (2003-2025), along with the calibrated
   Split Conformal Prediction q90 scale factors.

Outputs:
- data/processed/validation/hindcast_2003_2013_metrics.csv
- data/interim/models/prod_{target}_{lgbm|catboost}.*
- data/interim/models/conformal_q90.json
"""

from __future__ import annotations

import json
from pathlib import Path
import lightgbm as lgb
from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from tqdm import tqdm

from importlib.util import spec_from_file_location, module_from_spec

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
MODELS_DIR = INTERIM_DIR / "models"
VAL_DIR = ROOT / "data" / "processed" / "validation"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

_spec = spec_from_file_location("s23", str(ROOT / "src" / "05_stage2_3_train_validate.py"))
s23 = module_from_spec(_spec)
_spec.loader.exec_module(s23)

STAGE2_FEATURES = s23.STAGE2_FEATURES
TARGETS = s23.TARGETS
LGBM_PARAMS = s23.LGBM_PARAMS
CAT_PARAMS = s23.CAT_PARAMS


def main() -> None:
    print("Loading Stage 1 all-weather station dataset...", flush=True)
    df = pd.read_parquet(INTERIM_DIR / "bd_station_stage1_allweather.parquet")

    # 1. Blind 11-year Historical Hindcast Validation (Train 2014-2025 -> Test 2003-2013)
    tr_df = df[df["year"] >= 2014].reset_index(drop=True)
    te_df = df[df["year"] < 2014].reset_index(drop=True)
    print(f"\n[1/2] Blind Historical Hindcast: Train 2014-2025 ({len(tr_df):,}) -> Test 2003-2013 ({len(te_df):,})", flush=True)

    hind_preds = {}
    for res_c, base_c, _, name in tqdm(TARGETS, desc="Hindcast Targets", unit="target"):
        m_tr = tr_df[res_c].notna()
        p_res, _, _ = s23.fit_predict_ensemble(
            tr_df.loc[m_tr, STAGE2_FEATURES],
            tr_df.loc[m_tr, res_c],
            te_df[STAGE2_FEATURES],
        )
        hind_preds[name] = te_df[base_c].to_numpy() + p_res

    hind_df = s23.enforce_physics_and_derive(te_df, hind_preds)
    hind_metrics = s23.evaluate_all_variables(te_df, hind_df)
    hind_metrics.to_csv(VAL_DIR / "hindcast_2003_2013_metrics.csv", index=False)
    print("\n=== BLIND 11-YEAR HISTORICAL HINDCAST (2003-2013) ===", flush=True)
    print(hind_metrics.to_string(index=False), flush=True)

    # 2. Train Final Production Models on ALL 92,566 station-days (2003-2025)
    print(f"\n[2/2] Training Final Production Stage 2 Ensemble on ALL {len(df):,} station-days...", flush=True)
    for res_c, _, _, name in tqdm(TARGETS, desc="Production Models", unit="target"):
        m_all = df[res_c].notna()
        X_all = df.loc[m_all, STAGE2_FEATURES]
        y_all = df.loc[m_all, res_c]

        m_lgb = lgb.LGBMRegressor(**LGBM_PARAMS)
        m_lgb.fit(X_all, y_all)
        m_lgb.booster_.save_model(str(MODELS_DIR / f"prod_{name.lower()}_lgbm.txt"))

        m_cat = CatBoostRegressor(**CAT_PARAMS)
        m_cat.fit(X_all, y_all)
        m_cat.save_model(str(MODELS_DIR / f"prod_{name.lower()}_catboost.cbm"))
        tqdm.write(f"  [SAVED] prod_{name.lower()}_lgbm.txt + prod_{name.lower()}_catboost.cbm (N={len(y_all):,})")

    # Save calibrated conformal q90 scales from LOSO calibration
    conf = pd.read_csv(VAL_DIR / "conformal_calibration_metrics.csv")
    q90_map = {}
    key_map = {
        "Tmean (C)": "tmean",
        "Tmax (C)": "tmax",
        "Tmin (C)": "tmin",
        "Dewpoint Td (C)": "dewpointdep",
    }
    for _, row in conf.iterrows():
        q90_map[key_map[row["variable"]]] = float(row["q90_scale"])

    q90_path = MODELS_DIR / "conformal_q90.json"
    q90_path.write_text(json.dumps(q90_map, indent=2), encoding="utf-8")
    print(f"\nSaved conformal q90 scales -> {q90_path}", flush=True)
    print("Production models ready!", flush=True)


if __name__ == "__main__":
    main()
