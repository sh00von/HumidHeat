"""
10_plot_spatial_maps.py
-----------------------
Generates publication-grade (300 DPI) spatial maps for the HumidHeat paper:
- Fig5_National_1km_Heatwave_2024_and_Warming.png:
    (a) 2024-04-29 Peak Tmax (1 km)
    (b) 2024-04-29 Peak Wet-Bulb Tw (1 km)
    (c) 2024-04-29 Conformal 90% Uncertainty PI90 (1 km)
    (d) Pre-Monsoon (MAM) Warming Delta (2015-2024 minus 2003-2012, Tw)
- Fig6_Urban_30m_Microclimate_Dhaka_Rajshahi.png:
    30 m Tmax, Wet-Bulb Tw, and NDVI cooling contrast for Dhaka & Rajshahi
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent.parent
SPATIAL_1KM = ROOT / "data" / "processed" / "spatial_1km"
URBAN_30M = ROOT / "data" / "processed" / "urban_30m"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.family"] = "DejaVu Sans"


def read_masked(tif_path: Path, band_idx: int) -> tuple[np.ndarray, list[float]]:
    with rasterio.open(tif_path) as src:
        arr = src.read(band_idx).astype(np.float32)
        arr[arr == -9999.0] = np.nan
        b = src.bounds
        extent = [b.left, b.right, b.bottom, b.top]
    return arr, extent


def plot_fig5_national_1km() -> None:
    hw_tif = SPATIAL_1KM / "BD_HumidHeat_1km_2024-04-29.tif"
    delta_tif = SPATIAL_1KM / "BD_HumidHeat_1km_MAM_Warming_Delta.tif"
    if not (hw_tif.exists() and delta_tif.exists()):
        print("Skipping Fig5: 1 km GeoTIFFs not all present yet.", flush=True)
        return

    # Band indices: 2=Tmax_C, 6=Tw_Stull_C, 9=PI90_Tmax_C
    tmax, ext = read_masked(hw_tif, 2)
    tw, _ = read_masked(hw_tif, 6)
    pi90, _ = read_masked(hw_tif, 9)
    d_tw, _ = read_masked(delta_tif, 6)

    land_mask = (~np.isnan(tmax)).astype(float)
    xs = np.linspace(ext[0], ext[1], tmax.shape[1])
    ys = np.linspace(ext[3], ext[2], tmax.shape[0])

    cities = [
        ("Dhaka", 90.41, 23.81),
        ("Chattogram", 91.83, 22.36),
        ("Rajshahi", 88.60, 24.37),
        ("Khulna", 89.54, 22.82),
        ("Sylhet", 91.87, 24.90),
        ("Rangpur", 89.25, 25.74),
        ("Barishal", 90.35, 22.70),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 12.2), facecolor="white")
    specs = [
        (axes[0, 0], tmax, "YlOrRd", 32.0, 42.8, "both", "(a) Peak Daily Maximum Temp ($T_{max}$) — 29 Apr 2024", "$T_{max}$ (°C)", True),
        (axes[0, 1], tw, "PuRd", 21.5, 29.5, "both", "(b) Peak Wet-Bulb Temp ($T_w$) — 29 Apr 2024", "$T_w$ (°C)", False),
        (axes[1, 0], pi90, "GnBu", 1.75, 4.50, "max", "(c) Split Conformal 90% Uncertainty ($T_{max}$)", "Half-width (±°C)", False),
        (axes[1, 1], d_tw, "RdBu_r", -0.30, 0.30, "both", "(d) Pre-Monsoon $T_w$ Shift (2015–2024 minus 2003–2012)", "$\\Delta T_w$ (°C)", False),
    ]

    for r_idx, (ax, arr, cmap, vmin, vmax, extend, title, unit, show_cities) in enumerate(specs):
        ax.set_facecolor("#F8FAFC")
        im = ax.imshow(arr, extent=ext, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.contour(xs, ys, land_mask, levels=[0.5], colors="#334155", linewidths=0.55, zorder=3)
        ax.grid(True, linestyle=":", color="#94A3B8", alpha=0.45, linewidth=0.6)

        if show_cities:
            for name, lon, lat in cities:
                ax.scatter([lon], [lat], s=20, c="white", edgecolors="#0F172A", linewidths=0.9, zorder=5)
                dx, dy = (0.10, 0.08) if name not in ("Chattogram", "Barishal") else (-0.55, -0.18)
                if name == "Sylhet":
                    dx, dy = -0.35, 0.10
                ax.text(
                    lon + dx, lat + dy, name, fontsize=7.6, fontweight="bold", color="#0F172A", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.72),
                )

        ax.set_title(title, fontweight="bold", fontsize=10.5, loc="left", pad=8)
        ax.set_xticks([88, 89, 90, 91, 92])
        ax.set_yticks([21, 22, 23, 24, 25, 26])
        if r_idx >= 2:
            ax.set_xticklabels([f"{t}°E" for t in [88, 89, 90, 91, 92]], fontsize=9)
        else:
            ax.set_xticklabels([])
        if r_idx % 2 == 0:
            ax.set_yticklabels([f"{t}°N" for t in [21, 22, 23, 24, 25, 26]], fontsize=9)
        else:
            ax.set_yticklabels([])

        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
            spine.set_linewidth(0.8)

        cb = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.025, extend=extend, fraction=0.046)
        cb.set_label(unit, fontsize=9.2, fontweight="semibold")
        cb.ax.tick_params(labelsize=8.5)
        cb.outline.set_edgecolor("#CBD5E1")
        cb.outline.set_linewidth(0.7)

    fig.suptitle("HumidHeat Tier 1: National 1 km All-Weather Spatial Products", fontweight="bold", fontsize=13.5, y=0.992)
    fig.tight_layout(rect=[0, 0, 1, 0.978])
    out = FIG_DIR / "Fig5_National_1km_Heatwave_2024_and_Warming.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def plot_fig6_urban_30m() -> None:
    dhaka_tif = URBAN_30M / "BD_HumidHeat_30m_Dhaka_2024Heatwave.tif"
    raj_tif = URBAN_30M / "BD_HumidHeat_30m_Rajshahi_2024Heatwave.tif"
    if not (dhaka_tif.exists() and raj_tif.exists()):
        print("Skipping Fig6: 30 m Urban GeoTIFFs not present yet.", flush=True)
        return

    # Bands: 1=Tmax_30m, 3=Tw_30m, 6=NDVI_30m
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.5))
    for r_i, (city, tif) in enumerate([("Dhaka", dhaka_tif), ("Rajshahi", raj_tif)]):
        tmax, ext = read_masked(tif, 1)
        tw, _ = read_masked(tif, 3)
        ndvi, _ = read_masked(tif, 6)
        row_specs = [
            (tmax, "inferno", np.nanpercentile(tmax, 2), np.nanpercentile(tmax, 98), f"{city}: 30m $T_{{max}}$ (°C)"),
            (tw, "magma", np.nanpercentile(tw, 2), np.nanpercentile(tw, 98), f"{city}: 30m Wet-Bulb $T_w$ (°C)"),
            (ndvi, "YlGn", -0.1, 0.65, f"{city}: 30m Sentinel-2 NDVI"),
        ]
        for c_i, (arr, cmap, vmin, vmax, title) in enumerate(row_specs):
            ax = axes[r_i, c_i]
            im = ax.imshow(arr, extent=ext, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, fontweight="bold", fontsize=10.5)
            ax.tick_params(labelsize=8)
            fig.colorbar(im, ax=ax, shrink=0.80, pad=0.02)

    fig.suptitle("HumidHeat Tier 2: 30 m Intra-Urban Heatwave Microclimate & Green Cooling Contrast", fontweight="bold", fontsize=13, y=0.995)
    fig.tight_layout()
    out = FIG_DIR / "Fig6_Urban_30m_Microclimate_Dhaka_Rajshahi.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def main() -> None:
    plot_fig5_national_1km()
    plot_fig6_urban_30m()


if __name__ == "__main__":
    main()
