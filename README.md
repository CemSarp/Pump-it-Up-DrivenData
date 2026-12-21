# Pump it Up: Data Mining the Water Table

Predicting which water pumps in Tanzania work, need repair, or are broken, for the [DrivenData "Pump it Up" competition](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/).

The project has two parts:

- **Part I** (OPIM 390 term project): one random forest in R, leaderboard **0.8205**. See **[README_PART1.md](README_PART1.md)** and [`OPIM390_final_report.pdf`](OPIM390_final_report.pdf).
- **Part II** (this page): a Python study that tries many models on the same cross-validation folds and blends the best ones. Leaderboard **0.8311, rank 38**.

> **Author:** Cem Sarp Takım
> **Part II report:** [`report/report.pdf`](report/report.pdf)
> **Results site:** https://cemsarp.github.io/Pump-it-Up-DrivenData/

---

## Problem

Each row is one waterpoint (59,400 labelled training rows, 14,850 test rows, 40 columns). The model picks one of three classes:

| Label | Meaning | Share of training rows |
| --- | --- | --- |
| `functional` | Works, no repair needed | 54% |
| `functional needs repair` | Works but needs repair | 7% |
| `non functional` | Does not work | 38% |

The score is plain accuracy on the hidden test labels. The data is messy: missing values hide behind placeholders (`0`, `"unknown"`, `"-"`), several columns have thousands of spellings of the same name, and some coordinates fall outside Tanzania.

## Results

| Model | 5-fold CV accuracy | DrivenData leaderboard |
| --- | --- | --- |
| Part I: R random forest | 0.8142 | 0.8205 (rank ~1897) |
| Part II: best single model (XGBoost on new spatial features) | 0.8186 | |
| Part II: final ensemble, `submission_final.csv` | 0.8228 | 0.8309 (rank 42) |
| **Part II: ensemble + same-coordinate copy, `submission_final_coordcopy.csv`** | 0.8228 | **0.8311 (rank 38)** |

Part II gains **+0.86 points** in CV and **+1.06 points** on the leaderboard over Part I. The leaderboard comes in 0.6 to 0.8 points above CV in both parts, so the test set is a bit easier than the training folds. Only the CV numbers were used to choose models.

### Could it reach 0.84 or 0.85?

No credible evidence says so. We checked this specifically, because 0.85 claims show up online:

- The best documented public solution ([mtorreslanda/pump-it-up-water-table](https://github.com/mtorreslanda/pump-it-up-water-table), rank #6) scores 0.8304 on the leaderboard with 0.8242 CV, the same level as ours.
- That repo also has a CatBoost run with a "0.8501" CV that was never submitted: its target encoding let each row see its own label.
- [`experiments/leak_demo.py`](experiments/leak_demo.py) reproduces the trap. XGBoost scores 0.8152 CV normally, and **0.9426** once target encoding is computed on all training rows before the folds are split. That number is fake and collapses on the real test set.
- The other route to 0.85+ is looking up the test labels in the public Tanzania water point data, which is cheating.

We also tried the main ideas from the top public solution (step 7 below). None beat our ensemble beyond noise.

---

## Data

Download the three CSVs from the [competition data page](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) and put them in the project root with their original names. They are not redistributed here.

| File | Rows |
| --- | --- |
| `Pump_it_Up_Data_Mining_the_Water_Table_-_Training_set_values.csv` | 59,400 |
| `Pump_it_Up_Data_Mining_the_Water_Table_-_Training_set_labels.csv` | 59,400 |
| `Pump_it_Up_Data_Mining_the_Water_Table_-_Test_set_values.csv` | 14,850 |

## How to run

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/) (or pip). Versions are pinned in [`requirements.txt`](requirements.txt).

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
./pipeline.sh
```

`pipeline.sh` rebuilds every ensemble member, the ensemble, both submission files, the site data and the report figures. It takes about 2.5 hours on 16 cores. Set `THREADS` to change the core count. Every model uses the same folds, `StratifiedKFold(5, shuffle=True, random_state=42)`, so all scores can be compared and blended.

To run one experiment, call its script with the experiment name, for example:

```bash
.venv/bin/python experiments/classic.py xgb_fe3_s3
```

---

## Pipeline, step by step

### 1. Load and clean (`experiments/pump.py`)
Train and test are stacked so every label-free transformation is the same for both. Placeholder strings (`"0"`, `"unknown"`, `"none"`, `"-"`, blank) become missing values.

### 2. Impute geography (`pump.geo_impute`)
Invalid coordinates (longitude 0), `gps_height == 0` and `construction_year == 0` are filled with the mean of valid pumps in the same ward, then LGA, then region. Flags record which values were filled. This replaces Part I's single median.

### 3. Encode categories (`pump.rich_features`)
Every category keeps all its levels as integer codes instead of Part I's top-20/top-40 lumping, and high-cardinality columns also get a count column (how many pumps share the value). Dates become year, month, day of year and days since the first record, and `age = record_year - construction_year`. This step alone takes the random forest from 0.8118 to 0.8141.

### 4. Engineer label-free features (`experiments/classic.py`, feature set `fe3`)
This is the change that helped most. Nothing here uses the labels, so it cannot leak across folds.
- Statistics of the nearest pumps: distance to the closest 1, 10, 20 and 50 pumps, pumps within 1 km and 5 km, the neighbours' average age and height, and the share of neighbours that are gravity-fed, dry, never pay, handpumps and so on.
- Category combinations with counts (e.g. extraction type x waterpoint type, quantity x source).
- Cleaned and truncated funder/installer names, coordinates rotated by 15 to 60 degrees, distances to Dar es Salaam and Dodoma, k-means location clusters.

Removing the neighbour statistics costs XGBoost about 0.2 points.

### 5. Train three families of models, one git branch each
| Branch | What it tried | Best CV |
| --- | --- | --- |
| Classic ML ([`classic.py`](experiments/classic.py)) | XGBoost, random forest and CatBoost on `fe3` | **0.8186** (XGBoost, 3 seeds) |
| LM embeddings ([`lm.py`](experiments/lm.py)) | BGE-M3 sentence embeddings of the name columns, used to cluster spelling variants | 0.8166 (CatBoost) |
| Neural tabular ([`deep.py`](experiments/deep.py)) | MLP with embeddings, PLR numeric embeddings, 30 seeds, on the Apple GPU | 0.8128 |

Each model saves its out-of-fold and test probabilities in `experiments/oof/`. Full tables are in [`RESULTS_classic.md`](experiments/RESULTS_classic.md), [`RESULTS_lm.md`](experiments/RESULTS_lm.md) and [`RESULTS_deep.md`](experiments/RESULTS_deep.md). Earlier experiments, including target encoding and label-based neighbour features that did not help, are in [`RESULTS.md`](experiments/RESULTS.md).

### 6. Blend with hill climbing (`experiments/ensemble.py`)
Starting from nothing, the script repeatedly adds the model (repeats allowed) whose probabilities most improve accuracy. The selection counts become the weights. A second, nested 5-fold CV scores the blend, so the weights are never tuned on the rows they are scored on. From 13 candidates it keeps 8 tree models (XGBoost, random forests, CatBoost, LightGBM) for **0.8228** CV and writes `submission_final.csv`. The neural nets get zero weight: they agree with the trees on 93% of pumps and add nothing.

### 7. Try the top public solution's ideas (`experiments/push.py`)
To test the 0.85 claim, we rebuilt the main ideas from the rank-6 public solution on our folds ([`RESULTS_push.md`](experiments/RESULTS_push.md)):

| Idea | CV |
| --- | --- |
| 2016 runner-up random forest (frequency-encoded raw columns) | 0.8121 |
| Their Optuna-tuned XGBoost (depth 15, 1,500 rounds) | 0.8164 |
| Our best XGBoost + fold-safe neighbour label rates (their "+1 point" feature) | 0.8165 |
| Random forest with their extra features | 0.8168 |
| Any of these added to the ensemble, or a logistic-regression stack | 0.8222 to 0.8231 |

None beat the current ensemble (0.8228) by more than noise. [`ens_eval.py`](experiments/ens_eval.py) averages three nested-CV seeds for these comparisons.

### 8. Same-coordinate copy (`experiments/coordcopy.py`)
138 training pumps share exact coordinates with another training pump, and in leave-one-out, copying the label of the others was right every time. 34 test pumps sit on such coordinates, and copying changed 3 predictions. That gives `submission_final_coordcopy.csv`, which scored 0.8311 against 0.8309 without it.

### 9. Report and site (`experiments/build_site.py`, `report/`)
`build_site.py` writes all results into [`site/index.html`](site/index.html), a single self-contained page published on [GitHub Pages](https://cemsarp.github.io/Pump-it-Up-DrivenData/), and draws the report figures. [`report/report.tex`](report/report.tex) follows the sections of the Part I report.

---

## What worked and what did not

**Worked**
- Label-free spatial neighbour features (+0.2 to +0.4 points for the boosters).
- Keeping every category level with count encoding instead of lumping.
- Blending models that make different mistakes (random forest, XGBoost, CatBoost): about +0.4 points over the best single model.

**Did not help**
- Target encoding and label-based neighbour features: fold noise outweighed the signal.
- Language-model embeddings of names, neural nets, LightGBM and ExtraTrees alone.
- Everything from the top public solution (step 7).
- "Functional needs repair" stays the hardest class: recall is about 32%, because those pumps look like working ones in the data.

---

## Repository layout

```
.
├── README.md                  # Part II (this file)
├── README_PART1.md            # Part I: R random forest pipeline
├── Project_final.R            # Part I code
├── OPIM390_final_report.pdf   # Part I report
├── pipeline.sh                # Part II: rebuilds everything end to end
├── requirements.txt           # pinned Python dependencies
├── experiments/
│   ├── pump.py                # shared CV harness, cleaning, rich features, first models
│   ├── classic.py             # fe3 label-free features, XGBoost / RF / CatBoost
│   ├── lm.py                  # BGE-M3 name embeddings and clusters
│   ├── deep.py                # neural tabular models (PyTorch)
│   ├── ensemble.py            # hill-climbing ensemble -> submission_final.csv
│   ├── coordcopy.py           # same-coordinate copy -> submission_final_coordcopy.csv
│   ├── push.py, ens_eval.py   # top-public-solution ideas and ensemble comparison
│   ├── leak_demo.py           # how a fake 0.94 CV appears from target leakage
│   ├── eda.py, build_site.py  # EDA numbers, site data, report figures
│   └── RESULTS*.md, results*.csv, ensemble.json   # every logged score
├── site/index.html            # results site (GitHub Pages)
└── report/                    # Part II LaTeX report, PDF and figures
```

Not committed: the competition CSVs, `submission*.csv` and the probability caches in `experiments/oof/`. `pipeline.sh` recreates them.

## Notes
- All CV numbers are on the 59,400 training rows with the folds above. Leaderboard numbers are from DrivenData uploads on 2026-12-21.
- Scores within about 0.001 of each other are within noise.
