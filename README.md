# Annual KITRAL fuel maps for Chile <img src="docs/logo.png" align="right" width="130"/>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578973.svg)](https://doi.org/10.5281/zenodo.25578973)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-blue.svg)](LICENSE)
[![Data license: CC BY 4.0](https://img.shields.io/badge/data%20license-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

Code and data to reproduce the model and the annual 30 m maps of KITRAL fuel models in Chile. The current version (v1.0) covers the Maule, Ñuble and Biobío regions for 2019–2026.

## Framework

The maps are produced in two stages. In **Stage 1**, gradient boosting base learners (XGBoost, LightGBM, CatBoost) trained with the 2021 reference polygons are combined by a meta-learner (Meta-ExtraTrees), which is applied to the annual Sentinel-1/2 and topographic data cubes to predict, for each pixel and year (2019–2026), the KITRAL class and its confidence (margin between the two most probable classes). In **Stage 2**, transition rules flag implausible year-to-year changes, and the least confident predictions are corrected, giving a temporally consistent series of annual maps.

![Two-stage framework for annual KITRAL fuel mapping](docs/framework.png)

*Two-stage framework. Steps 1–3: probabilistic classification; steps 4–5: temporal correction. Maps and pixel series are schematic.*

## Workflow

| Step | Script | What it does |
|---|---|---|
| Data cube | `01_gee_datacube.js` | Google Earth Engine. Exports Sentinel-2 bands and indices, EVI statistics and Sentinel-1 for three periods (P1–P3), and NASADEM, TPI, landform and TWI, on a fixed 30 m grid. Run once per region and year. |
| Modeling data | `02_make_modeling_data.R` | Merges the regional cubes, computes roughness, rasterizes the reference polygons (≥ 75% purity) and writes `modeling_matrix.csv` (69 predictors) and `id_fuel.csv`. |
| Spatial folds | `03_spatial_folds.R` | 300 m blocks assigned to six folds: 1–4 base models, 5 meta-learner, 6 blind test. |
| Tuning | `04`–`06_tune_*.R` | Grid search for XGBoost, LightGBM and CatBoost with spatial cross-validation (folds 1–4). |
| Base models | `07`–`09_train_*.R` | Final base models with the best hyperparameters (best CV iteration × 1.33) and inverse class-frequency weights. |
| Stacking | `10_meta_learners_and_evaluation.R` | Meta-learners (Ridge, ExtraTrees, XGBoost) trained on fold 5; all models evaluated on fold 6. Writes the meta-feature cache used in step 15. |
| Predictors | `11_make_prediction_data.R` | Predictor extraction by blocks for one region and year. |
| Base probabilities | `12`–`14_predict_*.R` | CatBoost, XGBoost and LightGBM class probabilities. |
| Meta-ExtraTrees | `15_predict_meta_extratrees.R` | Meta-ExtraTrees probabilities and uncorrected annual map. |
| Temporal rules | `16_apply_temporal_rules.R` | Transition rules (I, P, G, X) and confidence-guided correction of the 2019–2026 series (2021 anchor, w = 1000; summed margin; margin > 0.5 at the series ends). |
| Final maps | `17_add_araucaria_cadastre.R` | Araucaria (BN02) added from the CONAF forest cadastre. Writes `Maps_Final_<year>/KITRAL_<Region>_<year>.tif`. |

`00_config.R` holds the settings shared by scripts 11–17 (folders, year, regions, threads).

## Running

Scripts 02–17 are plain R scripts, run from this folder with `Rscript`. By default all inputs and outputs are in the working directory; other folders can be set with `KITRAL_BASE`, `KITRAL_DATA`, `KITRAL_MODELS` and `KITRAL_RESULTS`.

```bash
Rscript 02_make_modeling_data.R
Rscript 03_spatial_folds.R
Rscript 04_tune_xgboost.R        # 04-06
Rscript 07_train_xgboost.R       # 07-09
Rscript 10_meta_learners_and_evaluation.R

# for each year 2019-2026 and region (Nuble, Maule, Biobio)
KITRAL_YEAR=2021 Rscript 11_make_prediction_data.R Maule
KITRAL_YEAR=2021 Rscript 12_predict_catboost.R Maule      # 12-14
KITRAL_YEAR=2021 Rscript 15_predict_meta_extratrees.R     # all regions

# once all years are predicted
KITRAL_MODE=chunk  Rscript 16_apply_temporal_rules.R
KITRAL_MODE=mosaic Rscript 16_apply_temporal_rules.R
KITRAL_YEAR=2021 Rscript 17_add_araucaria_cadastre.R      # each year
```

Scripts 11–16 are computationally heavy. The folder `slurm/` contains optional launchers to run them in parallel on a Slurm cluster (`launch_base_probabilities.sh`, `launch_temporal_rules.sh`, `run.sh`); set `KITRAL_BASE` and `KITRAL_CONDA_ENV` before using them.

### Requirements

- Google Earth Engine account (step 01).
- R with `sf`, `terra`, `data.table`, `dplyr`, `readr`, `caret`, `Matrix`, `xgboost`, `lightgbm`, `catboost`, `ranger`, `glmnet`, `PRROC`.

## Data

| File | Description |
|---|---|
| `rpc_kitral_fuels_2021.gpkg` | KITRAL reference polygons, delineated and field-verified in 2021 by the Red de Prevención Comunitaria (RPC; https://www.reddeprevencioncomunitaria.cl/). Available in the Zenodo record; place it in the working directory before running step 02. Users of these data must credit the RPC. |
| `kitral_lookup_table.csv` | KITRAL class codes and map values (`grid_value`), used by the code. |
| `kitral_legend.csv` | Map legend: pixel value, KITRAL code, class and group. |
| `transition_matrix_31x31.csv` | Transition type (I, P, G, X, S) between each pair of modelled classes (Table S4). |

Not included:
- GEE data cubes: regenerated with `01_gee_datacube.js`.
- Trained models: produced by scripts 07–09.
- CONAF vegetation cadastre (2024 regional updates), used in step 17: available from CONAF's Sistema de Información Territorial (https://sit.conaf.cl). Place the shapefiles in `cadastre/`.

## Maps

The annual maps (2019–2026, 30 m, UTM 18S, EPSG:32718) are in the Zenodo record (`kitral_annual_fuel_maps_v1.zip`): `Maps_Final_<year>/KITRAL_<Region>_<year>.tif`. Pixel values are the KITRAL classes below (also in `kitral_legend.csv`); 65535 = no data.

| Value | Code | Class | Group |
|---|---|---|---|
| 1 | PCH1 | Dense mesomorphic grassland | Pastures and agricultural covers |
| 2 | PCH2 | Sparse mesomorphic grassland | Pastures and agricultural covers |
| 3 | PCH3 | Dense hydromorphic grassland | Pastures and agricultural covers |
| 4 | PCH4 | Sparse hydromorphic grassland | Pastures and agricultural covers |
| 5 | PCH5 | Fruit trees, vineyards and orchards | Pastures and agricultural covers |
| 6 | MT01 | Dense mesomorphic shrubs | Native shrublands and young regeneration |
| 7 | MT02 | Medium / sparse mesomorphic shrubs | Native shrublands and young regeneration |
| 8 | MT03 | Dense hydromorphic shrubs | Native shrublands and young regeneration |
| 9 | MT04 | Medium / sparse hydromorphic shrubs | Native shrublands and young regeneration |
| 11 | MT06 | Ulex spp. spiny shrub formations | Native shrublands and young regeneration |
| 12 | MT07 | Non-evergreen native young stands | Native shrublands and young regeneration |
| 13 | MT08 | Evergreen native young stands | Native shrublands and young regeneration |
| 15 | BN02 | Araucaria araucana stands (from the CONAF cadastre) | Native forest |
| 16 | BN03 | Dense native woodland | Native forest |
| 17 | BN04 | Medium density native woodland | Native forest |
| 18 | BN05 | Sparse native woodland | Native forest |
| 19 | PL01 | Conifer 0 to 3 yrs, unmanaged | Conifer plantations (Pinus radiata) |
| 20 | PL02 | Conifer 4 to 11 yrs, unmanaged | Conifer plantations (Pinus radiata) |
| 21 | PL03 | Conifer 12 to 17 yrs, unmanaged | Conifer plantations (Pinus radiata) |
| 22 | PL04 | Conifer over 17 yrs, unmanaged | Conifer plantations (Pinus radiata) |
| 23 | PL05 | Conifer 4 to 11 yrs, managed | Conifer plantations (Pinus radiata) |
| 24 | PL06 | Conifer 12 to 17 yrs, managed | Conifer plantations (Pinus radiata) |
| 25 | PL07 | Conifer over 17 yrs, managed | Conifer plantations (Pinus radiata) |
| 26 | PL08 | Eucalyptus 0 to 3 yrs | Broadleaf plantations (Eucalyptus spp.) |
| 27 | PL09 | Eucalyptus 4 to 10 yrs | Broadleaf plantations (Eucalyptus spp.) |
| 28 | PL10 | Eucalyptus over 10 yrs | Broadleaf plantations (Eucalyptus spp.) |
| 29 | PL11 | Broadleaf or mixed plantations | Broadleaf plantations (Eucalyptus spp.) |
| 30 | DX01 | Clear-cut plantation slash | Harvest residues |
| 31 | DX02 | Clear-cut native forest slash | Harvest residues |
| 32 | SV01 | Water bodies | Non-fuel |
| 33 | SV02 | Urban and built-up areas | Non-fuel |
| 34 | SV03 | Bare soil and rock | Non-fuel |

## Licenses

- Code: MIT (`LICENSE`).
- Reference data and maps: CC BY 4.0.

> [!IMPORTANT]
> **Use of the reference data.** The KITRAL reference polygons (`rpc_kitral_fuels_2021.gpkg`) were delineated and field-verified by the **Red de Prevención Comunitaria (RPC)**. Any use of these data must credit the RPC (https://www.reddeprevencioncomunitaria.cl/).

## Acknowledgments

We thank the Red de Prevención Comunitaria (RPC) for providing the reference data, and acknowledge support from ANID (Chile) through project PINC230018.
