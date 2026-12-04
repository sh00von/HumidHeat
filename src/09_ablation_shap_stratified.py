"""
09_ablation_shap_stratified.py
------------------------------
Runs deep methodological analyses required for Q1 Scientific Data / ESSD review:
1. Ablation Study (LOSO Spatial CV):
   - Raw ERA5-Land
   - Direct ML (no residual formulation)
   - Residual ML without Stage 1 All-Weather LST
   - Residual LightGBM with Stage 1 LST
   - Full BD-HumidHeat Ensemble (LightGBM + CatBoost + All-Weather LST)
2. Spatial Leakage Quantification: Random 10-Fold CV vs. LOSO Spatial CV.
3. Stratified LOSO Validation by Season (DJF, MAM, JJAS, ON) and Climate Region.
4. TreeSHAP Physical Feature Importance across Tmax, Tmin, and Dewpoint Depression.

Outputs in data/processed/validation/:
- ablation_loso_summary.csv
- random_vs_loso_leakage.csv
- stratified_season_metrics.csv
- stratified_region_metrics.csv
- shap_feature_importance.csv
"""

from __future__ import annotations

from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
INTERIM_DIR = ROOT / "data" / "interim"
MODELS_DIR = INTERIM_DIR / "models"
VAL_DIR = ROOT / "data" / "processed" / "validation"

_spec = spec_from_file_location("s23", str(ROOT / "src" / "05_stage2_3_train_validate.py"))
s23 = module_from_spec(_spec)
_spec.loader.exec_module(s23)

STAGE2_FEATURES = s23.STAGE2_FEATURES
NO_LST_FEATURES = [c for c in STAGE2_FEATURES if not c.startswith("lst_")]
LGBM_PARAMS = s23.LGBM_PARAMS


def assign_season(month: pd.Series) -> pd.Series:
    return np.select(
        [month.isin([12, 1, 2]), month.isin([3, 4, 5]), month.isin([6, 7, 8, 9]), month.isin([10, 11])],
        ["Winter (DJF)", "Pre-Monsoon (MAM)", "Monsoon (JJAS)", "Post-Monsoon (ON)"],
        default="Other",
    )


def assign_region(df: pd.DataFrame) -> pd.Series:
    lat = df["lat"]
    lon = df["lon"]
    return np.select(
        [
            (lat >= 24.1) & (lon < 89.8),
            (lat >= 23.8) & (lon >= 90.8),
            (lat < 23.2) & (lon < 90.8),
            (lat < 23.5) & (lon >= 90.8),
        ],
        ["Northwest (Dry/Heat)", "Northeast (Sylhet Wet)", "Southwest (Coastal)", "Southeast (Coastal/Hills)"],
        default="Central (Dhaka/Delta)",
    )


def run_lgbm_loso(df: pd.DataFrame, features: list[str], y_col: str, base_col: str | None) -> np.ndarray:
    stations = sorted(df["station_id"].unique())
    oof = np.full(len(df), np.nan)
    valid = df[y_col].notna()
    for st in tqdm(stations, desc=f"Ablation ({y_col})", unit="st", leave=False):
        tr = valid & (df["station_id"] != st)
        te = df["station_id"] == st
        m = lgb.LGBMRegressor(**LGBM_PARAMS)
        m.fit(df.loc[tr, features], df.loc[tr, y_col])
        pred = m.predict(df.loc[te, features])
        oof[te] = pred if base_col is None else df.loc[te, base_col].to_numpy() + pred
    return oof


def run_random_10fold(df: pd.DataFrame, features: list[str], res_col: str, base_col: str) -> np.ndarray:
    valid = df[res_col].notna()
    idx = np.where(valid)[0]
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    oof = np.full(len(df), np.nan)
    for tr_i, te_i in tqdm(kf.split(idx), total=10, desc=f"Random10F ({res_col})", unit="fold", leave=False):
        tr_idx = idx[tr_i]
        te_idx = idx[te_i]
        m = lgb.LGBMRegressor(**LGBM_PARAMS)
        m.fit(df.iloc[tr_idx][features], df.iloc[tr_idx][res_col])
        oof[te_idx] = df.iloc[te_idx][base_col].to_numpy() + m.predict(df.iloc[te_idx][features])
    return oof


def eval_pair(obs: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, float]:
    m = np.isfinite(obs) & np.isfinite(pred)
    o, p = obs[m], pred[m]
    return (
        round(float(root_mean_squared_error(o, p)), 3),
        round(float(mean_absolute_error(o, p)), 3),
        round(float(r2_score(o, p)), 4),
        round(float(np.mean(p - o)), 3),
    )


def main() -> None:
    print("Loading Stage 1 & LOSO OOF datasets...", flush=True)
    df = pd.read_parquet(INTERIM_DIR / "bd_station_stage1_allweather.parquet")
    oof = pd.read_parquet(VAL_DIR / "loso_oof_predictions.parquet")

    # 1. Ablation Study on Tmax and Tmean (and extreme tail Tmax >= 38C)
    print("\n[1/4] Running LOSO Ablation Study (Direct ML vs No-LST vs Residual LGBM vs Ensemble)...", flush=True)
    ab_rows = []
    tail_mask = df["tmax_c"] >= 38.0

    for obs_c, res_c, base_c, ens_c, label in [
        ("tmean_c", "res_tmean_c", "era5_tmean_c", "pred_tmean_c", "Tmean"),
        ("tmax_c", "res_tmax_c", "era5_tmax_c", "pred_tmax_c", "Tmax"),
        ("tmin_c", "res_tmin_c", "era5_tmin_c", "pred_tmin_c", "Tmin"),
    ]:
        p_direct = run_lgbm_loso(df, STAGE2_FEATURES, obs_c, base_col=None)
        p_nolst = run_lgbm_loso(df, NO_LST_FEATURES, res_c, base_col=base_c)
        p_reslgb = run_lgbm_loso(df, STAGE2_FEATURES, res_c, base_col=base_c)
        p_ens = oof[ens_c].to_numpy()
        p_era5 = df[base_c].to_numpy()
        obs = df[obs_c].to_numpy()

        for mname, pred in [
            ("Raw ERA5-Land", p_era5),
            ("Direct LightGBM (No Residual)", p_direct),
            ("Residual LightGBM (No Stage-1 LST)", p_nolst),
            ("Residual LightGBM (+ Stage-1 LST)", p_reslgb),
            ("Full BD-HumidHeat (LGBM+CatBoost)", p_ens),
        ]:
            rmse, mae, r2, bias = eval_pair(obs, pred)
            tail_rmse = round(float(root_mean_squared_error(obs[tail_mask], pred[tail_mask])), 3) if label == "Tmax" else np.nan
            ab_rows.append({
                "variable": label,
                "variant": mname,
                "loso_rmse": rmse,
                "loso_mae": mae,
                "loso_r2": r2,
                "loso_bias": bias,
                "tail_tmax38_rmse": tail_rmse,
            })

    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(VAL_DIR / "ablation_loso_summary.csv", index=False)
    print(ab_df.to_string(index=False), flush=True)

    # 2. Spatial Leakage Audit: Random 10-Fold CV vs LOSO Spatial CV
    print("\n[2/4] Quantifying Spatial Autocorrelation Leakage (Random 10-Fold vs LOSO)...", flush=True)
    leak_rows = []
    for obs_c, res_c, base_c, ens_c, label in [
        ("tmean_c", "res_tmean_c", "era5_tmean_c", "pred_tmean_c", "Tmean"),
        ("tmax_c", "res_tmax_c", "era5_tmax_c", "pred_tmax_c", "Tmax"),
        ("tmin_c", "res_tmin_c", "era5_tmin_c", "pred_tmin_c", "Tmin"),
    ]:
        p_rand = run_random_10fold(df, STAGE2_FEATURES, res_c, base_c)
        r_rmse, _, r_r2, _ = eval_pair(df[obs_c].to_numpy(), p_rand)
        l_rmse, _, l_r2, _ = eval_pair(df[obs_c].to_numpy(), oof[ens_c].to_numpy())
        leak_rows.append({
            "variable": label,
            "random_10fold_rmse": r_rmse,
            "loso_spatial_rmse": l_rmse,
            "rmse_optimism_pct": round((1.0 - r_rmse / l_rmse) * 100.0, 2),
            "random_10fold_r2": r_r2,
            "loso_spatial_r2": l_r2,
        })
    leak_df = pd.DataFrame(leak_rows)
    leak_df.to_csv(VAL_DIR / "random_vs_loso_leakage.csv", index=False)
    print(leak_df.to_string(index=False), flush=True)

    # 3. Stratified Seasonal & Regional Validation
    print("\n[3/4] Computing Stratified Seasonal & Regional LOSO Metrics...", flush=True)
    oof["season"] = assign_season(oof["month"])
    oof["region"] = assign_region(oof)

    for grp_col, fname in [("season", "stratified_season_metrics.csv"), ("region", "stratified_region_metrics.csv")]:
        rows = []
        for gname, g in oof.groupby(grp_col):
            for obs_c, pred_c, base_c, label in [
                ("tmean_c", "pred_tmean_c", "era5_tmean_c", "Tmean"),
                ("tmax_c", "pred_tmax_c", "era5_tmax_c", "Tmax"),
                ("tw_stull_c", "pred_tw_c", "era5_tw_c", "Wet-Bulb Tw"),
            ]:
                rmse_m, mae_m, r2_m, bias_m = eval_pair(g[obs_c].to_numpy(), g[pred_c].to_numpy())
                rmse_e, _, _, _ = eval_pair(g[obs_c].to_numpy(), g[base_c].to_numpy())
                rows.append({
                    grp_col: gname,
                    "variable": label,
                    "N": int(g[obs_c].notna().sum()),
                    "era5_rmse": rmse_e,
                    "bdhh_rmse": rmse_m,
                    "bdhh_mae": mae_m,
                    "bdhh_r2": r2_m,
                    "bdhh_bias": bias_m,
                    "rmse_reduction_pct": round((1.0 - rmse_m / rmse_e) * 100.0, 2),
                })
        sdf = pd.DataFrame(rows)
        sdf.to_csv(VAL_DIR / fname, index=False)
        print(f"\n--- Stratified by {grp_col} ---", flush=True)
        print(sdf.to_string(index=False), flush=True)

    # 4. TreeSHAP Feature Importance on Production LightGBM Models
    print("\n[4/4] Computing TreeSHAP Feature Importance (5,000 stratified station-days)...", flush=True)
    sample_df = df.sample(n=min(5000, len(df)), random_state=42)[STAGE2_FEATURES]
    shap_rows = []
    for key, label in [("tmean", "Tmean Residual"), ("tmax", "Tmax Residual"), ("tmin", "Tmin Residual"), ("dewpointdep", "DewpointDep Residual")]:
        booster = lgb.Booster(model_file=str(MODELS_DIR / f"prod_{key}_lgbm.txt"))
        explainer = shap.TreeExplainer(booster)
        sv = explainer.shap_values(sample_df)
        mean_abs = np.mean(np.abs(sv), axis=0)
        total = float(np.sum(mean_abs))
        for feat, val in zip(STAGE2_FEATURES, mean_abs):
            shap_rows.append({
                "target": label,
                "feature": feat,
                "mean_abs_shap_c": round(float(val), 4),
                "importance_pct": round(float(val / total * 100.0), 2),
            })
    shap_df = pd.DataFrame(shap_rows).sort_values(["target", "mean_abs_shap_c"], ascending=[True, False])
    shap_df.to_csv(VAL_DIR / "shap_feature_importance.csv", index=False)
    print("\nTop 8 SHAP Drivers for Tmax & DewpointDep Residuals:", flush=True)
    for tgt in ["Tmax Residual", "DewpointDep Residual"]:
        print(f"\n[{tgt}]", flush=True)
        print(shap_df[shap_df["target"] == tgt].head(8).to_string(index=False), flush=True)

    print("\nAll ablation, leakage, stratified, and SHAP analyses complete!", flush=True)


if __name__ == "__main__":
    main()
