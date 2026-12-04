"""
08_generate_q1_figures.py
-------------------------
Generates 4 publication-grade (300 DPI) figures for the HumidHeat
Earth System Science Data (ESSD) manuscript in figures/.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "data" / "processed" / "validation"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.family"] = "DejaVu Sans"


def fig1_loso_validation() -> None:
    oof = pd.read_parquet(VAL_DIR / "loso_oof_predictions.parquet")
    loso = pd.read_csv(VAL_DIR / "loso_validation_metrics.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    panels = [
        ("tmean_c", "pred_tmean_c", "Tmean (C)", "(a) Daily Mean Air Temp ($T_{mean}$)"),
        ("tmax_c", "pred_tmax_c", "Tmax (C)", "(b) Daily Max Air Temp ($T_{max}$)"),
        ("tw_stull_c", "pred_tw_c", "Wet-Bulb Tw (C)", "(c) Wet-Bulb Temperature ($T_w$)"),
        ("swbgt_c", "pred_swbgt_c", "sWBGT (C)", "(d) Simplified WBGT (sWBGT)"),
    ]

    for ax, (obs_c, pred_c, var_key, title) in zip(axes.flat, panels):
        sub = oof[[obs_c, pred_c]].dropna()
        hb = ax.hexbin(sub[obs_c], sub[pred_c], gridsize=55, cmap="viridis", mincnt=1, bins="log")
        lo = float(min(sub[obs_c].min(), sub[pred_c].min()))
        hi = float(max(sub[obs_c].max(), sub[pred_c].max()))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.4, label="1:1 line")

        row = loso[loso["variable"] == var_key].iloc[0]
        txt = (
            f"LOSO $R^2$ = {row['ml_r2']:.3f}\n"
            f"RMSE = {row['ml_rmse']:.2f} °C (ERA5: {row['era5_rmse']:.2f})\n"
            f"KGE = {row['ml_kge']:.3f} | Bias = {row['ml_bias']:+.2f} °C\n"
            f"RMSE Reduction = −{row['rmse_reduction_pct']:.1f}%"
        )
        ax.text(
            0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=9.2, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="gray", alpha=0.92),
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Observed Station (°C)")
        ax.set_ylabel("HumidHeat Predicted (°C)")
        cb = fig.colorbar(hb, ax=ax, shrink=0.82)
        cb.set_label("log10(Count)")

    fig.suptitle("HumidHeat Leave-One-Station-Out (LOSO) Spatial Validation (N = 92,566 station-days)", fontweight="bold", y=0.995)
    fig.tight_layout()
    out = FIG_DIR / "Fig1_LOSO_Spatial_Validation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def fig2_heatwave_and_cloud_audit() -> None:
    hw = pd.read_csv(VAL_DIR / "heatwave_2023_2024_metrics.csv")
    cl = pd.read_csv(VAL_DIR / "cloud_regime_metrics.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel A: April 2023 & 2024 Heatwave CSI comparison
    x = np.arange(len(hw))
    w = 0.36
    short_labels = ["Tmax ≥ 36°C\n(Mild)", "Tmax ≥ 38°C\n(Moderate)", "Tmax ≥ 40°C\n(Severe)", "Tw ≥ 26°C\n(High)", "Tw ≥ 28°C\n(Dangerous)"]
    b1 = ax1.bar(x - w / 2, hw["ERA5_CSI"], width=w, label="Raw ERA5-Land", color="#7f8c8d", edgecolor="black", lw=0.6)
    b2 = ax1.bar(x + w / 2, hw["BDHH_CSI"], width=w, label="HumidHeat (LOSO)", color="#d62728", edgecolor="black", lw=0.6)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9)
    ax1.set_ylim(0, 0.90)
    ax1.set_ylabel("Critical Success Index (CSI)")
    ax1.set_title("(a) Apr 2023 & Apr 2024 Extreme Heatwave Detection Skill", fontweight="bold")
    ax1.legend(frameon=True)

    # Panel B: Clear vs Cloudy RMSE comparison
    xc = np.arange(len(cl))
    ax2.bar(xc - w / 2, cl["ERA5_Tmax_RMSE"], width=w, label="Raw ERA5-Land Tmax RMSE", color="#95a5a6", edgecolor="black", lw=0.6)
    ax2.bar(xc + w / 2, cl["Tmax_RMSE"], width=w, label="HumidHeat Tmax RMSE", color="#1f77b4", edgecolor="black", lw=0.6)
    ax2.plot(xc, cl["ERA5_Tw_RMSE"], "s--", color="#2c3e50", lw=1.8, markersize=7, label="Raw ERA5-Land Tw RMSE")
    ax2.plot(xc, cl["Tw_RMSE"], "o-", color="#2ca02c", lw=2.2, markersize=7, label="HumidHeat Tw RMSE")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(["Full Cloud\n(0/2 MODIS)", "Partial Cloud\n(1/2 MODIS)", "Clear Sky\n(2/2 MODIS)"], fontsize=9.5)
    ax2.set_ylabel("LOSO RMSE (°C)")
    ax2.set_ylim(0, 2.35)
    ax2.set_title("(b) All-Weather Accuracy Across Cloud Regimes", fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True, loc="upper right")

    fig.tight_layout()
    out = FIG_DIR / "Fig2_Heatwave_Skill_and_Cloud_Robustness.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def fig3_national_trends_and_hotspots() -> None:
    nat = pd.read_csv(PROC_DIR / "BD_HumidHeat_National_Annual_2003_2025.csv")
    ann = pd.read_csv(PROC_DIR / "BD_HumidHeat_64Districts_Annual_2003_2025.csv")

    # Exclude partial 2025 from annual sum trends if incomplete, or plot 2003-2024 full years
    nat_full = nat[nat["year"] <= 2024].copy()
    ann_full = ann[ann["year"] <= 2024].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: National Population-Weighted Heatwave Days & Severe Tw>=28C Person-Days
    ax1.plot(nat_full["year"], nat_full["pop_w_hw_tmax36_days"], "o-", color="#d62728", lw=2.0, label="Pop-W Heatwave Days (Tmax ≥ 36°C, ≥3d)")
    sl1, ic1, _, p1, _ = linregress(nat_full["year"], nat_full["pop_w_hw_tmax36_days"])
    ax1.plot(nat_full["year"], ic1 + sl1 * nat_full["year"], "--", color="#d62728", alpha=0.7, label=f"Trend: {sl1*10:+.1f} days/decade (p={p1:.3f})")

    ax1b = ax1.twinx()
    ax1b.bar(nat_full["year"], nat_full["total_person_days_tw28_M"], alpha=0.28, color="#1f77b4", label="National Exposure (Tw ≥ 28°C, M person-days)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Pop-Weighted Heatwave Days / Year", color="#d62728")
    ax1b.set_ylabel("Severe Humid-Heat Exposure (Million Person-Days)", color="#1f77b4")
    ax1.set_title("(a) Bangladesh Humid Heat & Exposure Trend (2003–2024)", fontweight="bold")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=8.3, loc="upper left", frameon=True)

    # Panel B: Top 15 Districts by Mean Annual Heatwave Days (2015-2024 recent decade)
    recent = ann_full[ann_full["year"] >= 2015].groupby("district", as_index=False).agg(
        hw_days=("heatwave_tmax36_days", "mean"),
        tw28_days=("severe_tw28_days", "mean"),
    ).sort_values("hw_days", ascending=False).head(15)

    y = np.arange(len(recent))
    ax2.barh(y, recent["hw_days"], color="#e67e22", edgecolor="black", lw=0.5, label="Heatwave Days (Tmax ≥ 36°C)")
    ax2.barh(y, recent["tw28_days"], color="#2980b9", alpha=0.85, edgecolor="black", lw=0.5, label="Severe Humid Days (Tw ≥ 28°C)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(recent["district"], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Annual Days (2015–2024)")
    ax2.set_title("(b) Top 15 Heat-Stressed Districts in Bangladesh", fontweight="bold")
    ax2.legend(fontsize=8.5, loc="lower right", frameon=True)

    fig.tight_layout()
    out = FIG_DIR / "Fig3_BD_National_Trends_and_District_Hotspots.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def fig4_benchmark_rmse_and_conformal() -> None:
    loso = pd.read_csv(VAL_DIR / "loso_validation_metrics.csv")
    loyo = pd.read_csv(VAL_DIR / "loyo_validation_metrics.csv")
    conf = pd.read_csv(VAL_DIR / "conformal_calibration_metrics.csv")

    vars_c = ["Tmean (C)", "Tmax (C)", "Tmin (C)", "Dewpoint Td (C)", "Wet-Bulb Tw (C)", "sWBGT (C)"]
    l_sub = loso[loso["variable"].isin(vars_c)].set_index("variable").loc[vars_c]
    y_sub = loyo[loyo["variable"].isin(vars_c)].set_index("variable").loc[vars_c]

    fig = plt.figure(figsize=(13.6, 5.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[2.3, 1.0], hspace=0.14, wspace=0.25)

    # Panel (a): Grouped RMSE Comparison + Direct % Reduction Badges
    ax1 = fig.add_subplot(gs[:, 0])
    x = np.arange(len(vars_c))
    w = 0.25
    ax1.bar(x - w, l_sub["era5_rmse"], width=w, label="Raw ERA5-Land baseline", color="#94A3B8", edgecolor="#475569", lw=0.6, zorder=3)
    ax1.bar(x, l_sub["ml_rmse"], width=w, label="HumidHeat (LOSO Spatial CV)", color="#0072B2", edgecolor="#004C77", lw=0.6, zorder=3)
    ax1.bar(x + w, y_sub["ml_rmse"], width=w, label="HumidHeat (LOYO Temporal CV)", color="#009E73", edgecolor="#00664B", lw=0.6, zorder=3)

    for idx, (e_val, m_val, red) in enumerate(zip(l_sub["era5_rmse"], l_sub["ml_rmse"], l_sub["rmse_reduction_pct"])):
        ax1.text(
            idx + w * 0.35, max(e_val, m_val) + 0.045,
            f"−{red:.1f}%",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#005587",
            bbox=dict(boxstyle="round,pad=0.16", fc="#EFF6FF", ec="#BFDBFE", lw=0.6),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["$T_{\\mathrm{mean}}$", "$T_{\\mathrm{max}}$", "$T_{\\mathrm{min}}$", "$T_d$", "$T_w$", "sWBGT"], fontsize=10)
    ax1.set_ylabel("Root Mean Square Error (°C)", fontweight="semibold")
    ax1.set_ylim(0, 2.24)
    ax1.set_title("(a) Benchmark Error Reduction Across Cross-Validation Regimes", fontweight="bold", pad=10, loc="left")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.grid(axis="x", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.5, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="upper right")

    # Panel (b) Top: Empirical Coverage (%) on zoomed 78-96% axis (zero overlap with stems or 90% line)
    ax2_top = fig.add_subplot(gs[0, 1])
    xc = np.arange(len(conf))
    cov = conf["empirical_coverage_pct"].values
    hw_med = conf["median_pi90_halfwidth_c"].values

    ax2_top.axhspan(88.0, 92.0, color="#E2E8F0", alpha=0.55, zorder=1, label="Nominal 90% ± 2% zone")
    ax2_top.axhline(90.0, color="#DC2626", ls="--", lw=1.6, zorder=2, label="Nominal 90.0% target")

    for i, c_val in enumerate(cov):
        ax2_top.plot([i, i], [78.0, c_val], color="#7C3AED", lw=3.0, solid_capstyle="round", zorder=3)
        ax2_top.scatter([i], [c_val], s=95, color="#6D28D9", edgecolors="white", linewidths=1.4, zorder=4)
        # Clean white pill background so digits never collide with vertical stems or target line
        if c_val >= 89.8:
            ax2_top.text(
                i, c_val + 1.0, f"{c_val:.1f}%", ha="center", va="bottom",
                fontsize=8.8, fontweight="bold", color="#1E293B", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#E2E8F0", lw=0.6),
            )
        else:
            ax2_top.text(
                i, c_val - 1.25, f"{c_val:.1f}%", ha="center", va="top",
                fontsize=8.8, fontweight="bold", color="#1E293B", zorder=5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#E2E8F0", lw=0.6),
            )

    ax2_top.set_xlim(-0.55, len(conf) - 0.45)
    ax2_top.set_ylim(78.0, 96.5)
    ax2_top.set_xticks(xc)
    ax2_top.set_xticklabels([])
    ax2_top.set_ylabel("Empirical Coverage (%)", fontweight="semibold")
    ax2_top.set_title("(b) Split Conformal 90% Interval Calibration & Width", fontweight="bold", pad=10, loc="left")
    ax2_top.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2_top.grid(axis="x", visible=False)
    ax2_top.spines["top"].set_visible(False)
    ax2_top.spines["right"].set_visible(False)
    ax2_top.legend(fontsize=8.1, frameon=True, facecolor="white", edgecolor="#CBD5E1", loc="lower right")

    # Panel (b) Bottom: Median 90% PI Half-Width (±°C) strip
    ax2_bot = fig.add_subplot(gs[1, 1])
    w_bars = ax2_bot.bar(xc, hw_med, width=0.46, color="#DDD6FE", edgecolor="#6D28D9", lw=1.0, zorder=3)
    for bar, val in zip(w_bars, hw_med):
        ax2_bot.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"±{val:.2f}°C", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#4C1D95")

    ax2_bot.set_xlim(-0.55, len(conf) - 0.45)
    ax2_bot.set_ylim(0, 2.55)
    ax2_bot.set_xticks(xc)
    ax2_bot.set_xticklabels(["$T_{\\mathrm{mean}}$", "$T_{\\mathrm{max}}$", "$T_{\\mathrm{min}}$", "Dewpoint $T_d$"], fontsize=10)
    ax2_bot.set_ylabel("Median $\\mathrm{PI}_{90}$\nHalf-Width (°C)", fontweight="semibold", fontsize=9.2)
    ax2_bot.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2_bot.grid(axis="x", visible=False)
    ax2_bot.spines["top"].set_visible(False)
    ax2_bot.spines["right"].set_visible(False)

    out = FIG_DIR / "Fig4_Benchmark_RMSE_and_Conformal_Calibration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)


def main() -> None:
    print("Generating Q1 publication figures (300 DPI)...", flush=True)
    fig1_loso_validation()
    fig2_heatwave_and_cloud_audit()
    fig3_national_trends_and_hotspots()
    fig4_benchmark_rmse_and_conformal()
    print(f"All 4 figures saved in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
