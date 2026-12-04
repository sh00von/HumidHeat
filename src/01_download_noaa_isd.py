"""
01_download_noaa_isd.py
-----------------------
Downloads the official NOAA NCEI Integrated Surface Database (ISD) station inventory,
identifies all Bangladesh stations active between 2003 and 2025, and downloads their
hourly observation CSVs from NCEI Global Hourly Access.

Why Global Hourly (ISD) instead of GSOD?
- Allows exact conversion to Bangladesh Standard Time (UTC+6) before daily aggregation.
- Preserves WMO quality-control flags for temperature (TMP) and dewpoint (DEW).
"""

from __future__ import annotations

import concurrent.futures
import io
import time
from pathlib import Path
import pandas as pd
import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
RAW_STATIONS_DIR = ROOT / "data" / "raw" / "stations"
HOURLY_DIR = RAW_STATIONS_DIR / "isd_hourly"
RAW_STATIONS_DIR.mkdir(parents=True, exist_ok=True)
HOURLY_DIR.mkdir(parents=True, exist_ok=True)

ISD_HISTORY_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
GLOBAL_HOURLY_BASE = "https://noaa-global-hourly-pds.s3.amazonaws.com"

START_YEAR = 2003
END_YEAR = 2025
MAX_WORKERS = 16


def fetch_bd_station_inventory() -> pd.DataFrame:
    print(f"Downloading NOAA ISD station inventory from {ISD_HISTORY_URL} ...", flush=True)
    resp = requests.get(ISD_HISTORY_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), dtype=str)

    # NOAA FIPS code for Bangladesh is 'BG'
    df["LAT_F"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["LON_F"] = pd.to_numeric(df["LON"], errors="coerce")
    df["ELEV_F"] = pd.to_numeric(df["ELEV(M)"], errors="coerce")
    df["BEGIN_I"] = pd.to_numeric(df["BEGIN"], errors="coerce")
    df["END_I"] = pd.to_numeric(df["END"], errors="coerce")

    bd = df[
        (df["CTRY"].str.strip() == "BG")
        & (df["LAT_F"].between(20.3, 26.8))
        & (df["LON_F"].between(87.8, 92.8))
        & (df["END_I"] >= START_YEAR * 10000 + 101)
    ].copy()

    bd["STATION_ID"] = bd["USAF"].str.strip().str.zfill(6) + bd["WBAN"].str.strip().str.zfill(5)
    bd = bd.sort_values(["BEGIN_I", "STATION_ID"]).reset_index(drop=True)

    out_path = RAW_STATIONS_DIR / "bd_isd_stations.csv"
    bd.to_csv(out_path, index=False)
    print(f"Found {len(bd)} Bangladesh ISD stations active in {START_YEAR}-{END_YEAR}.", flush=True)
    print(f"Saved metadata to: {out_path}", flush=True)
    return bd


def is_valid_isd_csv(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with path.open("rb") as f:
            head = f.read(64)
        return b'"STATION"' in head and b'"DATE"' in head
    except OSError:
        return False


def download_one(station_id: str, year: int) -> tuple[str, int, str]:
    out_dir = HOURLY_DIR / station_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{year}.csv"

    if is_valid_isd_csv(out_file):
        return (station_id, year, "cached")

    url = f"{GLOBAL_HOURLY_BASE}/{year}/{station_id}.csv"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and r.content[:64].find(b'"STATION"') != -1:
                out_file.write_bytes(r.content)
                return (station_id, year, "ok")
            elif r.status_code in (403, 404):
                if out_file.exists():
                    out_file.unlink()
                return (station_id, year, "404")
            else:
                time.sleep(1.5 * (attempt + 1))
        except requests.RequestException:
            time.sleep(2.0 * (attempt + 1))
    return (station_id, year, "failed")


def main() -> None:
    bd = fetch_bd_station_inventory()

    tasks: list[tuple[str, int]] = []
    for _, row in bd.iterrows():
        sid = row["STATION_ID"]
        b_yr = max(START_YEAR, int(row["BEGIN_I"]) // 10000)
        e_yr = min(END_YEAR, int(row["END_I"]) // 10000)
        for yr in range(b_yr, e_yr + 1):
            tasks.append((sid, yr))

    print(f"Scheduled {len(tasks)} station-year files for download (workers={MAX_WORKERS})...", flush=True)
    counts = {"ok": 0, "cached": 0, "404": 0, "failed": 0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(download_one, sid, yr) for sid, yr in tasks]
        pbar = tqdm(
            concurrent.futures.as_completed(futures),
            total=len(tasks),
            desc="NOAA ISD BD Download",
            unit="file",
        )
        for fut in pbar:
            _, _, status = fut.result()
            counts[status] += 1
            pbar.set_postfix(counts, refresh=False)

    print("\nDownload summary:", counts, flush=True)
    # Report how many stations have at least 1 downloaded file
    active_stations = [
        p.name for p in HOURLY_DIR.iterdir()
        if p.is_dir() and any(p.glob("*.csv"))
    ]
    print(f"Stations with >= 1 year of hourly data: {len(active_stations)}", flush=True)


if __name__ == "__main__":
    main()
