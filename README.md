# Terrain-Only Classification of the Palu Tsunami Inundation

Classification of land points around Palu Bay as inundated or not inundated by the 28 September 2018 tsunami, using elevation, slope and distance to the coastline. Models are compared under random and spatial block cross-validation, with predictive uncertainty (Deep Ensemble) and SHAP analysis.


## Repository structure

```
├── README.md
├── requirements.txt
├── src/        palu_tsunami_pipeline.ipynb
├── configs/    experiment settings
├── results/    tables (.csv), figures/ and the final dataset with fold assignments
├── paper/      manuscript
└── LICENSE     code license
```

## Data sources

The raw data are not included in this repository.

| Data | Source | License |
|---|---|---|
| Bathymetry-topography grid and inundation polygons | 4TU.ResearchData, https://doi.org/10.4121/19168442.v1 | CC BY-NC 4.0 |
| Coastline as of 1 September 2018 | OpenStreetMap, queried through the Overpass API | ODbL |

The derived dataset in `results/` is based on these sources and keeps their license terms.

## Setup

The notebook was written for Google Colab.

1. Download the data from the 4TU link and save `bathymetry.zip` and `optical_data_polygons_inundation.zip` to `MyDrive/FP SML/DATA/`.
2. Open `src/palu_tsunami_pipeline.ipynb` in Colab and mount Google Drive.
3. Install the packages:

```
pip install -r requirements.txt
```

Outputs are written to `MyDrive/FP SML/REVISED_DEDUP/`. To use another folder, change `REV` in the notebook.

## Reproducing the results

Run the notebook from top to bottom (sections 1 to 10, then the cells after section 10). Later cells reuse variables and files from earlier ones.

| Paper item | Notebook location | Saved file |
|---|---|---|
| Table IV (semivariogram ranges) | cell "range validation" and Output 2.3 | printed |
| Table V (spatial folds) | Output 2.5 | `palu_folds_final.csv` |
| Table VI (fold-wise performance) | Output 5.3 and the threshold-rule cell | `results_baseline.csv`, `results_ft.csv`, `results_bathtub.csv` |
| Table VII (pooled performance) | Output 6.2; precision and recall with the snippet below | `table_pooled.csv`, `oof_predictions.csv` |
| Table VIII (random minus spatial) | Output 7.2 | `table_bootstrap.csv` |
| Table IX (PR-AUC per fold) | Wilcoxon cell (last cell) | printed |
| Table X (within 1 km) | 1 km evaluation cell | printed |
| Table XI (training buffer) | buffer cell (second to last) | printed |
| Table XII and XVI (ensemble) | Output 8.4 | `table_uncertainty.csv`, `table_ensemble_size.csv` |
| Table XIII and XIV (SHAP) | Outputs 9.2 to 9.4 | `tabel_shap_ringkas.csv`, `shap_xgb_per_fold.csv`, `shap_ft_per_fold.csv` |
| Table XV (ablation) | Outputs 9.6 and 9.7 | `tabel_ablasi.csv`, `ablasi_per_fold.csv` |
| Fig. 2 (folds) | Output 10.4 | `fig_folds.png` |
| Fig. 3 (seeds) | Output 10.8 | `fig_seed_variation.png` |
| Fig. 4 (reliability) | Output 10.6 | `fig_reliability.png` |
| Fig. 5 (uncertainty map) | Output 10.5 | `fig_uncertainty_map.png` |
| Fig. 6 and 7 (SHAP) | Output 10.7 | `fig_shap_beeswarm.png`, `fig_shap_dependence.png` |

Tables I to III describe the data and model settings, Table XVII summarises the hypotheses, and Fig. 1 is a hand-drawn framework.

Precision and recall for Table VII (run after section 6):

```python
import pandas as pd
from sklearn.metrics import precision_score, recall_score

o = pd.read_csv(f"{REV}/oof_predictions.csv")
for key, g in o.groupby(["scheme", "model"]):
    print(key, round(precision_score(g.y, g.pred), 3), round(recall_score(g.y, g.pred), 3))
```

The threshold-rule row uses the TP, FP and FN counts from the threshold-rule cell.

## Seeds and main settings

| Setting | Value |
|---|---|
| Fold assignment and sampling seed | 42 |
| Folds | 6 (random stratified and spatial block) |
| Spatial block size | 3.6 km |
| FT-Transformer seeds | 10 (0 to 9) |
| Deep Ensemble size | 5 |
| Bootstrap resamples | 5,000 |

Results can differ slightly across hardware and library versions.

## Hardware

Google Colab, CPU only [check and add the CPU and RAM]. Training the 120 FT-Transformer models took about 73 minutes.
