# Pump it Up: Data Mining the Water Table

A Random Forest pipeline in R for the [DrivenData "Pump it Up: Data Mining the Water Table"](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/) competition. The task is to predict the operating condition of water pumps across Tanzania from a mix of categorical and numerical attributes.

> **Course:** OPIM 390 — Term Project
> **Authors:** Cem Sarp Takım (32245) · Enes Arkaç (32309)
> **Final report:** [`OPIM390_final_report.pdf`](OPIM390_final_report.pdf)

---

## Problem

This is a **supervised multi-class classification** problem. Each row is one waterpoint, and the model assigns it to one of three classes:

| Label | Meaning |
| --- | --- |
| `functional` | Operational, no repairs needed (majority class, ~54%) |
| `functional needs repair` | Operational but needs repair (minority class) |
| `non functional` | Not operational |

The central challenge is data quality: many **high-cardinality categorical** fields (some behaving like identifiers), **hidden missingness** encoded as placeholder strings (`"unknown"`, `"none"`, `"-"`) or zeros, and **noisy geographic** coordinates outside Tanzania.

## Results

| Metric | Score |
| --- | --- |
| Best 5-fold CV accuracy | **0.8142** |
| Final model OOB accuracy | **0.8172** |
| DrivenData test (leaderboard) | **0.8205** (rank ~1897) |
| Selected hyperparameters | `mtry = 5`, `min.node.size = 3`, `splitrule = "gini"` |

The model is strongest on `functional` and `non functional`; the minority `functional needs repair` class is the hardest (most errors get confused with `functional`), consistent with the class imbalance.

---

## Repository layout

```
.
├── Project_final.R            # End-to-end pipeline (EDA → preprocessing → tuning → model → submission)
├── OPIM390_final_report.pdf   # Written report (problem, EDA, methodology, results)
├── README.md
└── .gitignore
```

The raw competition CSVs and generated `submission*.csv` files are **not** committed (see [Data](#data) below).

## Data

The three input files come from the DrivenData competition and must be downloaded from your account (they are not redistributed here, per the competition terms):

| File | Rows | Description |
| --- | --- | --- |
| `Pump_it_Up_..._-_Training_set_values.csv`  | 59,400 | Training features (40 columns) |
| `Pump_it_Up_..._-_Training_set_labels.csv`  | 59,400 | Training labels (`id`, `status_group`) |
| `Pump_it_Up_..._-_Test_set_values.csv`      | 14,850 | Test features (labels hidden) |

Download them from the [competition data page](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) and place all three in the project root, keeping their original filenames.

## How to run

### Requirements
- **R** ≥ 4.1 (tested logic targets dplyr ≥ 1.1, forcats ≥ 1.0)
- R packages:

```r
install.packages(c("ranger", "ggplot2", "corrplot", "caret",
                   "tidyverse", "doParallel"))
```

### Steps
1. Put the three DrivenData CSVs (see [Data](#data)) in the project root.
2. Set the working directory to the project root (in RStudio: *Session → Set Working Directory → To Source File Location*).
3. Run the script:

```bash
Rscript Project_final.R
```

This produces all EDA/model plots and writes `submission_final.csv` (an `id`, `status_group` file ready to upload to DrivenData). Training uses a fixed `set.seed(42)` and a 600-tree CV grid followed by a 2000-tree final model, parallelized across all detected cores — expect a few minutes on a typical laptop.

---

## Pipeline overview

The script in [`Project_final.R`](Project_final.R) follows the same structure as the report:

### 1. Exploratory Data Analysis (pre-cleaning)
- **Target distribution** — confirms class imbalance (Figure 1).
- **Missing/zero rates** — surfaces hidden missingness across features (Figure 2).
- **Cardinality** — flags identifier-like fields such as `wpt_name` (30k+ levels) and `subvillage` (~20k) (Figure 3).

### 2–3. Merge & clean
Train and test are merged before preprocessing so transformations stay consistent. The target is removed during preprocessing to prevent leakage. Placeholder tokens (`"0"`, `"unknown"`, `"none"`, `"-"`, …) are normalized to `NA`.

### 4–7. Feature engineering
- **Dates:** `record_year`, `record_month` from `date_recorded`.
- **Pump age:** `construction_year == 0 → NA`, median-imputed, with an `age_imputed_flag`; `pump_age = record_year − construction_year` (negatives/NA replaced by the median).
- **Geo validity:** invalid coordinates flagged (`loc_invalid`), set to `NA`, then median-imputed from *training* values only; `missing_height` flag for `gps_height == 0`.
- **Skew:** `amount_log = log1p(amount_tsh)`, `pop_log = log1p(population)`.

### 8. High-cardinality lumping
`fct_lump_n` keeps the top 20 levels for `funder`, `installer`, `scheme_name` and top 40 for `ward`, `subvillage`, bucketing the rest as `"Other"`. Remaining characters become factors; missing categories become an explicit `"Unknown"` level.

### 9. Feature selection
Dropped: identifiers (`id`, `wpt_name`), bookkeeping (`recorded_by`, `date_recorded`), columns replaced by engineered versions (`amount_tsh`, `population`, `construction_year`), redundant group/class duplicates (`*_group`, `*_class`, `payment_type`, `scheme_management`), and low-information `num_private`.

### 10. Hyperparameter tuning
5-fold CV (`createFolds`) grid search over `mtry ∈ {4,5,6,8,10,12}` and `min.node.size ∈ {1,3,5}` with `splitrule = "gini"`, scored by mean CV accuracy (Figure 11/5 in the report).

### 11. Final model & diagnostics
`ranger` Random Forest with 2000 trees on the full training set using the best CV parameters, `importance = "impurity"`. Produces top-feature importances (Figure 12/6 — `quantity` ranks first, followed by geographic and operational features) and an OOB confusion-matrix heatmap (Figure 13/7).

### 12. Prediction & submission
Predicts the test set and writes `submission_final.csv`.

---

## Notes
- Re-running with the same data and seed reproduces the reported CV/OOB figures.
- The committed `Project_final.R` no longer hardcodes an absolute working directory; set it to the repo root before running.
