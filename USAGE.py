"""
USAGE.py
--------
Quick-start examples demonstrating how researchers from Public Health, Energy,
Agriculture, and GIS can use the HumidHeat dataset outputs (Bangladesh 2003-2025 benchmark) out of the box.
"""

from pathlib import Path
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"


def example_1_epidemiology_district_panel() -> None:
    """Load 64-district daily heat stress & uncertainty for health/mortality regressions."""
    df = pd.read_parquet(PROC / "BD_HumidHeat_64Districts_Daily_2003_2025.parquet")
    dhaka = df[(df["district"] == "Dhaka") & (df["year"] == 2024) & (df["month"] == 4)]
    print("Dhaka April 2024 Heatwave Summary:")
    print(f"  Mean Tmax: {dhaka['tmax_c'].mean():.2f} C (Peak: {dhaka['tmax_c'].max():.2f} C)")
    print(f"  Mean Wet-Bulb Tw: {dhaka['tw_stull_c'].mean():.2f} C (Peak: {dhaka['tw_stull_c'].max():.2f} C)")
    print(f"  Heatwave days (Tmax>=36C, >=3d): {dhaka['heatwave_tmax36_3d'].sum()} days")
    print(f"  Mean 90% Conformal PI half-width (Tmax): +/-{dhaka['pi90_tmax_c'].mean():.2f} C")


def example_2_energy_cooling_degree_days() -> None:
    """Compute annual Cooling Degree Days (CDD26) & population-weighted demand."""
    ann = pd.read_csv(PROC / "BD_HumidHeat_National_Annual_2003_2025.csv")
    print("\nNational Population-Weighted CDD26 (Last 5 Full Years):")
    print(ann[ann["year"].between(2020, 2024)][["year", "pop_w_cdd26_sum", "pop_w_tropical_nights", "total_person_days_tw28_M"]])


def example_3_gis_1km_geotiff() -> None:
    """Inspect a 1 km National GeoTIFF or 30 m Urban Heatwave Snapshot."""
    tif_1km = PROC / "spatial_1km" / "BD_HumidHeat_1km_2024-04-29.tif"
    if tif_1km.exists():
        with rasterio.open(tif_1km) as src:
            print(f"\n1km GeoTIFF bands ({tif_1km.name}):", src.descriptions)
            tw = src.read(6, masked=True)
            print(f"  National 1km Wet-Bulb Tw range on 2024-04-29: {float(tw.min()):.2f} to {float(tw.max()):.2f} C")


if __name__ == "__main__":
    example_1_epidemiology_district_panel()
    example_2_energy_cooling_degree_days()
    example_3_gis_1km_geotiff()
