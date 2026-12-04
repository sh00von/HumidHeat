# HumidHeat: All-Weather Humid Heat Stress Dataset for Bangladesh

[![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24828307.svg)](https://doi.org/10.5281/zenodo.24828307)
[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24829546.svg)](https://doi.org/10.5281/zenodo.24829546)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**HumidHeat** is an open, reproducible machine-learning and Google Earth Engine (GEE) framework for generating high-resolution, cloud-free, station-calibrated humid heat stress records with calibrated 90% prediction intervals. Because every satellite and reanalysis covariate relies solely on global public Earth Engine collections (`ECMWF/ERA5_LAND/HOURLY`, `MODIS/061/MOD11A1`, `MYD11A1`, `MOD13A2`, `COPERNICUS/DEM/GLO30_2024_1`, `JRC/GSW1_4`, `WorldPop`, `Landsat 8/9`, `Sentinel-2`) paired with NOAA Integrated Surface Database (`ISD`) weather stations, the full workflow can be redeployed across any humid tropical or subtropical region.

As its flagship 23-year benchmark (**2003–2025**, 8,401 days), HumidHeat delivers a multi-tier dataset for **Bangladesh** anchored to **36 WMO-quality-controlled synoptic stations** (`100,122` valid station-days; `33` mainland stations with `92,566` station-days for spatial cross-validation).

---

## Key Methodological Stages

1. **All-Weather Cloud Reconstruction (Stage 1):** Fills `56.9%` daytime and `51.1%` nighttime tropical cloud gaps in 1 km MODIS Land Surface Temperature (`LST`) using residual LightGBM driven by local-time ERA5-Land downward solar radiation (`ssrd`), soil moisture (`swvl1`), terrain, and seasonal harmonics.
2. **RFsp Residual Ensemble Downscaling (Stage 2):** An equally weighted LightGBM + CatBoost ensemble predicts `Station − ERA5-Land` residuals using **Random Forest Spatial Features (RFsp)** anchor distances (preventing rectilinear `lat`/`lon` tree-split seams) and hard physical consistency bounds ($T_{\min} \le T_{\text{mean}} \le T_{\max}$, dewpoint depression $\Delta T_d \ge 0$).
3. **Split Conformal Uncertainty Quantification (Stage 3):** Calibrated 90% prediction interval half-widths ($\mathrm{PI}_{90}$) scaled by inter-model spread on held-out calibration stations (`86.7%–90.7%` empirical coverage).
4. **Physiological Stress & Multi-Scale Products (Stage 4):** Derives Stull Wet-Bulb Temperature ($T_w$), NOAA Heat Index (`HI`), Simplified Wet-Bulb Globe Temperature (`sWBGT`), Apparent Temperature (`AT`), Cooling Degree Days (`CDD24`, `CDD26`), multi-day heatwave spell flags, 1 km national rasters, and energy-conserving 30 m urban heat snapshots.

---

## Validation Summary (Leave-One-Station-Out Spatial CV, $N = 92{,}566$)

| Variable | Raw ERA5-Land RMSE (Bias) | HumidHeat LOSO RMSE (Bias) | $R^2$ | KGE | RMSE Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$T_{\text{mean}}$ (°C)** | 1.387 (−0.561) | **1.000 (−0.054)** | 0.9456 | 0.9664 | **−27.9%** |
| **$T_{\max}$ (°C)** | 1.806 (−0.987) | **1.275 (+0.002)** | 0.8811 | 0.9214 | **−29.4%** |
| **$T_{\min}$ (°C)** | 1.551 (−0.346) | **1.348 (−0.039)** | 0.9297 | 0.9571 | **−13.1%** |
| **Dewpoint $T_d$ (°C)** | 1.298 (−0.548) | **1.061 (−0.015)** | 0.9518 | 0.9759 | **−18.3%** |
| **Relative Humidity (%)** | 7.085 (+0.002) | **5.371 (+0.024)** | 0.7201 | 0.8136 | **−24.2%** |
| **Wet-Bulb $T_w$ (°C)** | 1.032 (−0.513) | **0.819 (−0.034)** | 0.9653 | **0.9826** | **−20.7%** |
| **NOAA Heat Index (°C)** | 5.198 (−2.947) | **3.759 (−0.045)** | 0.8570 | 0.9091 | **−27.7%** |
| **sWBGT (°C)** | 1.464 (−0.911) | **0.994 (−0.011)** | 0.9505 | 0.9709 | **−32.1%** |

* **Extreme Humid Heat Detection (April 2023 & April 2024):** Under strict LOSO spatial holdout on dangerous $T_w \ge 28^\circ\text{C}$ days, Critical Success Index (`CSI`) improves more than threefold from **0.117** (raw ERA5-Land) to **0.403** (`POD`: `0.117 -> 0.485`).

---

## Repository Layout

```text
├── src/
│   ├── rfsp_utils.py                       # Continuous RFsp radial anchor distances
│   ├── 01_download_noaa_isd.py             # Download NOAA ISD hourly station CSVs
│   ├── 02_qc_stations.py                   # WMO QC & UTC+6 diurnal aggregation
│   ├── 03_build_feature_table.py           # Merge station records + GEE covariates
│   ├── 04_stage1_lst_gapfill.py            # Stage 1 All-Weather 1 km LST reconstruction
│   ├── 05_stage2_3_train_validate.py       # LOSO, LOYO, Conformal PI90 & Heatwave CSI
│   ├── 06_train_production_models.py       # 2003–2013 blind hindcast + final models
│   ├── 07_generate_64districts_dataset.py  # Build Daily/Monthly/Annual/National tables
│   ├── 08_generate_q1_figures.py           # Validation & trend figures (Figs 1–4)
│   ├── 09_ablation_shap_stratified.py      # Leakage, ablations, stratified & TreeSHAP audits
│   └── 10_plot_spatial_maps.py             # 1 km national & 30 m urban maps (Figs 5–6)
├── gee/
│   ├── 01_extract_station_covariates.py    # Station ERA5-Land, MODIS, DEM, Water extraction
│   ├── 02_extract_64districts_covariates.py# District-level GEE extraction (2003–2025)
│   ├── 03_generate_1km_spatial_grids.py    # 1 km national heatwave & climatology GeoTIFFs
│   └── 04_generate_30m_urban_snapshots.py  # 30 m Landsat/Sentinel-2 urban heat snapshots
├── USAGE.py                                # Quick-start Python usage examples
├── requirements.txt                        # Python dependencies
├── CITATION.cff                            # Machine-readable citation metadata
└── LICENSE                                 # MIT license for pipeline source code
```

---

## Installation & Environment Setup

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

For scripts under `gee/`, authenticate Earth Engine and export your Google Cloud project ID before running:

```bash
earthengine authenticate
# Linux / macOS:
export GEE_PROJECT="your-gee-project-id"
# Windows PowerShell:
# $env:GEE_PROJECT="your-gee-project-id"
```

---

## End-to-End Reproducibility Pipeline

Run scripts from the repository root in order:

```bash
# 1. Station ingestion and WMO quality control (UTC+6 BST)
python src/01_download_noaa_isd.py
python src/02_qc_stations.py

# 2. Earth Engine extractions at stations and 64 district polygons
python gee/01_extract_station_covariates.py
python gee/02_extract_64districts_covariates.py

# 3. Feature engineering, Stage 1 gap-filling, cross-validation, and production models
python src/03_build_feature_table.py
python src/04_stage1_lst_gapfill.py
python src/05_stage2_3_train_validate.py
python src/06_train_production_models.py

# 4. Generate Tier 1 tabular outputs, Tier 1/2 GeoTIFFs, ablations, and figures
python src/07_generate_64districts_dataset.py
python gee/03_generate_1km_spatial_grids.py
python gee/04_generate_30m_urban_snapshots.py
python src/08_generate_q1_figures.py
python src/09_ablation_shap_stratified.py
python src/10_plot_spatial_maps.py
```

---

## Delivered Dataset Products (Bangladesh 2003–2025 Benchmark)

Pre-computed datasets (`32` files, `346.73 MB`) are archived under a CC BY 4.0 license on Zenodo ([https://doi.org/10.5281/zenodo.24829546](https://doi.org/10.5281/zenodo.24829546)) so downstream users can skip raw satellite processing:

* `BD_HumidHeat_64Districts_Daily_2003_2025.parquet` / `.csv` (`537,664 x 31`): Daily 64-district series with temperature, humidity, heat-stress indices (`Tw`, `HI`, `sWBGT`, `AT`), `CDD24`/`CDD26`, heatwave flags, `pi90_*`, and `qa_lst_clear_flag`.
* `BD_HumidHeat_64Districts_Monthly_2003_2025.csv` (`17,664 x 23`) & `BD_HumidHeat_64Districts_Annual_2003_2025.csv` (`1,472 x 21`): Monthly and annual district summaries with population-weighted person-days of exposure.
* `BD_HumidHeat_National_Annual_2003_2025.csv` (`23 x 10`): Population-weighted national annual heat trends (`WorldPop 100 m`).
* `spatial_1km/BD_HumidHeat_1km_*.tif`: Five 11-band 1 km GeoTIFFs (`2023-04-15`, `2024-04-29`, `MAM 2003–2012`, `MAM 2015–2024`, decadal delta).
* `urban_30m/BD_HumidHeat_30m_<City>.tif` + `BD_HumidHeat_30m_Urban_Inequity_Summary.csv`: Eight 8-band 30 m city GeoTIFFs across Dhaka, Chattogram, Rajshahi, Khulna, Sylhet, Rangpur, Barishal, and Cumilla.

Once `data/processed/` is placed locally, run:

```bash
python USAGE.py
```

---

## License & Citation

* **Source code (`src/`, `gee/`, `USAGE.py`):** Released under the [MIT License](LICENSE).
* **Dataset outputs:** Released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
* See [CITATION.cff](CITATION.cff) for structured citation metadata.
