# kura-clover-hsi-biomass
Hyperspectral imaging based biomass estimation.
# Kura clover biomass from robot-mounted snapshot hyperspectral imaging

Code and plot-level data for *Robotic snapshot hyperspectral imaging and a tabular foundation model for non-destructive biomass phenotyping of Kura clover*.

The primary model is CI-TabPFN (TabPFN v2 on 150 canopy-integrated spectral, canopy, vegetation-index and cube features). The Canopy-Integrated Stacked Ensemble (CISE) is the conventional reference. Over 40 stratified 70/30 partitions of 300 plots (211 Spring, 89 Fall), CI-TabPFN reached a mean held-out R² of 0.66 ± 0.11 (median 0.68).

## Contents
| Folder | Purpose |
|---|---|
| `01_feature_extraction/` | Plot-level spectra and canopy extent (`kura_build_features.py`); within-canopy cube descriptors (`kura_cube_features.py`) from the segmented cubes |
| `02_analysis/` | Feature construction, quality screen, the 40 stratified 70/30 partitions, CISE and conventional learners (`cise_r2_improvement.py`, `round2_completion.py`), CI-TabPFN (`pooled_v2.py`, `newprimary.py`), deep-learning comparators (`deep_comparators40.py`), strict Spring-to-Fall transfer (`strict_transfer_v2.py`, `kura_strict_model.py`), sensitivity analysis on all 311 records (`sens311_fm.py`) and summary statistics with corrected resampled t-tests and 95% CIs (`summarize_round2.py`, `summarize_round3.py`) |
| `results/` | Per-partition results used in the manuscript (CSV) and `final_numbers.json` |
| `data/kura_plot_features_300.csv` | Modelling table: 300 plots, season, dry biomass (g) and the 150 predictors |

## Reproducing the analysis
1. `pip install -r requirements.txt` (Python 3.10). TabPFN downloads its pretrained weights on first use.
2. Set `KURA_DATA_ROOT` to the folder that contains `Avg_refl_cube_june/`, `Avg_refl_cube_oct/` and `Updated_Spectra_Caches/`.
3. Feature extraction: `python 01_feature_extraction/kura_build_features.py` and `python 01_feature_extraction/kura_cube_features.py`.
4. Analyses (from `02_analysis/`), for example `python newprimary.py preds`, `python newprimary.py ablation`, `python newprimary.py rededge2`,
   `python sens311_fm.py`, `python strict_transfer_v2.py`, `python deep_comparators40.py transformer`; then `python summarize_round3.py`.
   All long runs append one row per partition and resume where they stopped.
5. Partitions: stratified on pooled biomass quintiles with seeds 0-19 and 100-119 (`round2_completion.split`).

Raw hyperspectral cubes are available from the corresponding author on reasonable request.

## License
Code is released under the MIT License (see `LICENSE`).
