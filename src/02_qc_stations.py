"""
02_qc_stations.py
-----------------
WMO-standard quality control and Bangladesh Standard Time (UTC+6) daily aggregation
for NOAA ISD hourly observations across Bangladesh (2003-2025).

Outputs:
- data/interim/bd_stations_daily_qc.parquet (and .csv)
- data/interim/bd_station_qc_summary.csv (Table 1 summary for manuscript)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
RAW_STATIONS_DIR = ROOT / "data" / "raw" / "stations"
HOURLY_DIR = RAW_STATIONS_DIR / "isd_hourly"
INTERIM_DIR = ROOT / "data" / "interim"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

VALID_QC_FLAGS = {"0", "1", "4", "5", "9"}
MIN_OBS_PER_DAY = 6  # BMD synoptic schedule is 3-hourly (8/day); >=6 ensures diurnal coverage


def parse_isd_scaled(series: pd.Series, scale: float = 10.0) -> pd.Series:
    """Parse ISD 'value,qc' string fields like '+0285,1' -> 28.5 if QC is valid."""
    parts = series.astype(str).str.split(",", expand=True)
    if parts.shape[1] < 2:
        return pd.Series(np.nan, index=series.index)
    vals = pd.to_numeric(parts[0], errors="coerce")
    qc = parts[1].str.strip()
    valid = qc.isin(VALID_QC_FLAGS) & (vals.abs() < 9000)
    return np.where(valid, vals / scale, np.nan)


def calc_rh_alduchov(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """Relative humidity (%) via Alduchov & Eskridge (1996) Magnus formula."""
    e_td = np.exp((17.625 * td_c) / (243.04 + td_c))
    e_t = np.exp((17.625 * t_c) / (243.04 + t_c))
    return np.clip(100.0 * (e_td / e_t), 0.1, 100.0)


def calc_tw_stull(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Wet-bulb temperature (C) via Stull (2011) empirical equation."""
    return (
        t_c * np.arctan(0.151977 * np.sqrt(rh_pct + 8.313659))
        + np.arctan(t_c + rh_pct)
        - np.arctan(rh_pct - 1.676331)
        + 0.00391838 * (rh_pct ** 1.5) * np.arctan(0.023101 * rh_pct)
        - 4.686035
    )


def calc_noaa_heat_index(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """NOAA Heat Index (C) via Rothfusz regression with standard adjustments."""
    t_f = t_c * 9.0 / 5.0 + 32.0
    rh = rh_pct

    # Simple Steadman formula first
    hi_simple = 0.5 * (t_f + 61.0 + ((t_f - 68.0) * 1.2) + (rh * 0.094))
    avg_hi = 0.5 * (hi_simple + t_f)

    # Full Rothfusz regression when avg_hi >= 80 F
    hi_full = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * (t_f ** 2)
        - 0.05481717 * (rh ** 2)
        + 0.00122874 * (t_f ** 2) * rh
        + 0.00085282 * t_f * (rh ** 2)
        - 0.00000199 * (t_f ** 2) * (rh ** 2)
    )

    # Low-humidity adjustment
    low_adj = ((13.0 - rh) / 4.0) * np.sqrt(np.clip((17.0 - np.abs(t_f - 95.0)) / 17.0, 0.0, None))
    hi_full = np.where((rh < 13.0) & (t_f >= 80.0) & (t_f <= 112.0), hi_full - low_adj, hi_full)

    # High-humidity adjustment
    high_adj = ((rh - 85.0) / 10.0) * ((87.0 - t_f) / 5.0)
    hi_full = np.where((rh > 85.0) & (t_f >= 80.0) & (t_f <= 87.0), hi_full + high_adj, hi_full)

    hi_f = np.where(avg_hi >= 80.0, hi_full, hi_simple)
    return (hi_f - 32.0) * 5.0 / 9.0


def calc_swbgt(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """Simplified WBGT (ABM / Willett & Sherwood 2012): 0.567*T + 0.393*e + 3.94."""
    e_hpa = 6.1094 * np.exp((17.625 * td_c) / (243.04 + td_c))
    return 0.567 * t_c + 0.393 * e_hpa + 3.94


def process_station(station_id: str, meta_row: pd.Series) -> tuple[pd.DataFrame, dict]:
    st_dir = HOURLY_DIR / station_id
    files = sorted(st_dir.glob("*.csv"))
    if not files:
        return pd.DataFrame(), {}

    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=lambda c: c in {"DATE", "TMP", "DEW"}, dtype=str, low_memory=False)
            if not df.empty and {"DATE", "TMP", "DEW"}.issubset(df.columns):
                frames.append(df)
        except Exception:
            continue

    if not frames:
        return pd.DataFrame(), {}

    raw = pd.concat(frames, ignore_index=True)
    raw["dt_utc"] = pd.to_datetime(raw["DATE"], errors="coerce", utc=True)
    raw = raw.dropna(subset=["dt_utc"])
    raw["dt_bst"] = raw["dt_utc"] + pd.Timedelta(hours=6)
    raw["date_bst"] = raw["dt_bst"].dt.floor("D")
    raw["hour_bst"] = raw["dt_bst"].dt.hour

    raw["t_c"] = parse_isd_scaled(raw["TMP"], scale=10.0)
    raw["td_c"] = parse_isd_scaled(raw["DEW"], scale=10.0)

    # Hourly physical range checks (Bangladesh climatology)
    raw.loc[(raw["t_c"] < 0.0) | (raw["t_c"] > 50.0), "t_c"] = np.nan
    raw.loc[(raw["td_c"] < -5.0) | (raw["td_c"] > 40.0), "td_c"] = np.nan
    # Reject severe psychrometer inversion (Td > T + 0.5C), clip tiny rounding <= 0.5C
    bad_inv = raw["td_c"] > (raw["t_c"] + 0.5)
    raw.loc[bad_inv, "td_c"] = np.nan
    raw["td_c"] = np.minimum(raw["td_c"], raw["t_c"])

    # Drop duplicate timestamps per station
    raw = raw.drop_duplicates(subset=["dt_bst"])

    # Require both daytime (06-18 BST) and nighttime (00-05 or 18-23 BST) coverage
    raw["is_day"] = raw["hour_bst"].between(6, 17)
    raw["is_night"] = ~raw["is_day"]

    g = raw.groupby("date_bst", as_index=False).agg(
        n_obs_t=("t_c", "count"),
        n_obs_td=("td_c", "count"),
        n_day=("t_c", lambda s: s[raw.loc[s.index, "is_day"]].count()),
        n_night=("t_c", lambda s: s[raw.loc[s.index, "is_night"]].count()),
        tmean_c=("t_c", "mean"),
        tmax_c=("t_c", "max"),
        tmin_c=("t_c", "min"),
        td_mean_c=("td_c", "mean"),
    )

    n_total_days = len(g)
    # Keep days with sufficient diurnal coverage
    valid_cov = (g["n_obs_t"] >= MIN_OBS_PER_DAY) & (g["n_day"] >= 2) & (g["n_night"] >= 2)
    g = g[valid_cov].copy()
    g = g.sort_values("date_bst").reset_index(drop=True)

    if g.empty:
        return pd.DataFrame(), {}

    # Daily persistence check (>5 consecutive identical tmean rounded to 0.1)
    t_round = g["tmean_c"].round(1)
    run_id = (t_round != t_round.shift()).cumsum()
    run_len = t_round.groupby(run_id).transform("size")
    flag_persist = run_len > 5

    # Single-day jump check (>15 C jump on consecutive calendar days)
    day_diff = g["date_bst"].diff().dt.days
    temp_jump = g["tmean_c"].diff().abs()
    flag_jump = (day_diff == 1) & (temp_jump > 15.0)

    # Physical ordering check
    flag_order = (g["tmin_c"] > g["tmean_c"]) | (g["tmean_c"] > g["tmax_c"])

    # Remove flagged rows
    flagged = flag_persist | flag_jump | flag_order
    g = g[~flagged].copy()

    # Dewpoint validity: require >= MIN_OBS_PER_DAY and Td <= Tmean
    g.loc[g["n_obs_td"] < MIN_OBS_PER_DAY, "td_mean_c"] = np.nan
    g["td_mean_c"] = np.minimum(g["td_mean_c"], g["tmean_c"])
    g["dewpoint_dep_c"] = g["tmean_c"] - g["td_mean_c"]

    # Derived heat stress metrics at station level
    g["rh_mean_pct"] = calc_rh_alduchov(g["tmean_c"].to_numpy(), g["td_mean_c"].to_numpy())
    g["tw_stull_c"] = calc_tw_stull(g["tmean_c"].to_numpy(), g["rh_mean_pct"].to_numpy())
    g["hi_noaa_c"] = calc_noaa_heat_index(g["tmax_c"].to_numpy(), g["rh_mean_pct"].to_numpy())
    g["swbgt_c"] = calc_swbgt(g["tmax_c"].to_numpy(), g["td_mean_c"].to_numpy())

    g["station_id"] = station_id
    g["station_name"] = meta_row["STATION NAME"]
    g["lat"] = float(meta_row["LAT_F"])
    g["lon"] = float(meta_row["LON_F"])
    g["elev_m"] = float(meta_row["ELEV_F"]) if pd.notna(meta_row["ELEV_F"]) else np.nan

    summary = {
        "station_id": station_id,
        "station_name": meta_row["STATION NAME"],
        "lat": float(meta_row["LAT_F"]),
        "lon": float(meta_row["LON_F"]),
        "elev_m": float(meta_row["ELEV_F"]) if pd.notna(meta_row["ELEV_F"]) else np.nan,
        "start_date": str(g["date_bst"].min().date()),
        "end_date": str(g["date_bst"].max().date()),
        "raw_days": n_total_days,
        "valid_days_t": len(g),
        "valid_days_td": int(g["td_mean_c"].notna().sum()),
        "flagged_persist": int(flag_persist.sum()),
        "flagged_jump": int(flag_jump.sum()),
        "mean_tmean_c": round(float(g["tmean_c"].mean()), 2),
        "max_tmax_c": round(float(g["tmax_c"].max()), 2),
        "max_tw_c": round(float(g["tw_stull_c"].max()), 2),
    }
    return g, summary


def main() -> None:
    meta = pd.read_csv(RAW_STATIONS_DIR / "bd_isd_stations.csv", dtype={"STATION_ID": str})
    all_daily = []
    summaries = []

    print(f"Starting WMO-standard QC & UTC+6 aggregation for {len(meta)} BD stations...", flush=True)
    pbar = tqdm(meta.iterrows(), total=len(meta), desc="WMO Station QC", unit="station")
    total_valid_days = 0
    for _, row in pbar:
        sid = row["STATION_ID"]
        sname = str(row["STATION NAME"])[:22]
        pbar.set_postfix_str(f"{sid} ({sname}) | days={total_valid_days:,}")
        df_st, summ = process_station(sid, row)
        if not df_st.empty:
            all_daily.append(df_st)
            summaries.append(summ)
            total_valid_days += len(df_st)
            tqdm.write(
                f"  [OK] {sid} {sname:<22} | {summ['start_date']}..{summ['end_date']} | "
                f"valid_T={summ['valid_days_t']:,} | valid_Td={summ['valid_days_td']:,} | "
                f"max_Tmax={summ['max_tmax_c']}C | max_Tw={summ['max_tw_c']}C"
            )
        else:
            tqdm.write(f"  [SKIP] {sid} {sname:<22} | no valid diurnal coverage")

    if not all_daily:
        raise RuntimeError("No valid station records found. Run 01_download_noaa_isd.py first.")

    full = pd.concat(all_daily, ignore_index=True)

    # Cross-station spatial outlier check (> 4 sigma from same-day cross-station median, when >= 5 stations report)
    day_stats = full.groupby("date_bst")["tmean_c"].agg(["count", "median", "std"]).reset_index()
    day_stats.columns = ["date_bst", "day_n_st", "day_med_t", "day_std_t"]
    full = full.merge(day_stats, on="date_bst", how="left")
    spatial_outlier = (
        (full["day_n_st"] >= 5)
        & (full["day_std_t"] > 0.5)
        & ((full["tmean_c"] - full["day_med_t"]).abs() > 4.0 * full["day_std_t"])
    )
    n_spatial_out = int(spatial_outlier.sum())
    full = full[~spatial_outlier].drop(columns=["day_n_st", "day_med_t", "day_std_t"])

    full = full.sort_values(["station_id", "date_bst"]).reset_index(drop=True)
    summary_df = pd.DataFrame(summaries).sort_values("valid_days_t", ascending=False).reset_index(drop=True)

    out_parquet = INTERIM_DIR / "bd_stations_daily_qc.parquet"
    out_csv = INTERIM_DIR / "bd_stations_daily_qc.csv"
    out_summary = INTERIM_DIR / "bd_station_qc_summary.csv"

    full.to_parquet(out_parquet, index=False)
    full.to_csv(out_csv, index=False)
    summary_df.to_csv(out_summary, index=False)

    print(f"\nQC Complete! Spatial outliers removed: {n_spatial_out}", flush=True)
    print(f"Total valid stations: {len(summary_df)}", flush=True)
    print(f"Total valid station-days: {len(full):,}", flush=True)
    print(f"Date range: {full['date_bst'].min().date()} to {full['date_bst'].max().date()}", flush=True)
    print(f"Saved: {out_parquet}", flush=True)
    print(f"Saved: {out_summary}", flush=True)
    print("\nTop 15 stations by valid days:", flush=True)
    print(summary_df[["station_id", "station_name", "start_date", "end_date", "valid_days_t", "valid_days_td", "max_tmax_c", "max_tw_c"]].head(15).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
