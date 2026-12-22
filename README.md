# Pump it Up: Data Mining the Water Table

Predicting which water pumps in Tanzania work, need repair, or are broken, for the [DrivenData "Pump it Up" competition](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/).

> **Result: 0.8325 accuracy, rank 8 of 8,776 on the DrivenData leaderboard (top 0.1%).** The #1 team has 0.8335.

> **Author:** Cem Sarp Takım
> **Results site (best place to start):** https://cemsarp.github.io/Pump-it-Up-DrivenData/
> **Part II report:** [`report/report.pdf`](report/report.pdf)
> **Part I (R random forest):** [README_PART1.md](README_PART1.md) and [`OPIM390_final_report.pdf`](OPIM390_final_report.pdf)

The project has two parts:

- **Part I** (OPIM 390 term project): one random forest in R. Leaderboard 0.8205, rank ~1,897.
- **Part II** (this page): a Python study that tries 85 models on the same cross-validation folds and combines the best ones. Leaderboard **0.8325, rank 8**.

---

## Contents
1. [The problem](#the-problem)
2. [Results](#results)
3. [Key ideas in plain words](#key-ideas-in-plain-words)
4. [Pipeline, step by step](#pipeline-step-by-step)
5. [What worked and what did not](#what-worked-and-what-did-not)
6. [Could it reach 0.85?](#could-it-reach-085)
7. [Data and how to run](#data)
8. [Repository layout](#repository-layout)

---

## The problem

Each row is one waterpoint: 59,400 labelled training rows, 14,850 test rows, 40 columns (location, water source, pump type, who built and runs it, when it was built, and so on). The model picks one of three classes:

| Label | Meaning | Share of training rows |
| --- | --- | --- |
| `functional` | Works, no repair needed | 54% |
| `functional needs repair` | Works but needs repair | 7% |
| `non functional` | Does not work | 38% |

The score is plain accuracy on the hidden test labels. The data is messy: missing values hide behind placeholders (`0`, `"unknown"`, `"-"`), names like funders have thousands of spellings, and some coordinates fall outside Tanzania.

## Results

Every upload, in order. CV is our own 5-fold cross-validation on the training data. Leaderboard is DrivenData's score on the hidden test set.

| # | Submission | What changed | CV | Leaderboard | Rank |
| --- | --- | --- | --- | --- | --- |
| 1 | Part I: R random forest | starting point | 0.8142 | 0.8205 | ~1,897 |
| 2 | `submission_final.csv` | new features + hill-climbed ensemble of 8 tree models | 0.8228 | 0.8309 | 42 |
| 3 | `submission_final_coordcopy.csv` | + copy labels at identical coordinates (3 rows) | 0.8228 | 0.8311 | 38 |
| 4 | `submission_seeds_hill.csv` | + extra seeds, hill climbing | 0.8227 | 0.8310 | |
| 5 | `submission_seeds_mean.csv` | + extra seeds, plain average of 10 models | 0.8231 | 0.8312 | |
| **6** | **`submission_seeds_lr.csv`** | **+ extra seeds, logistic-regression stack of 16 models** | **0.8232** | **0.8325** | **8** |

What the numbers say:
- Part II improves on Part I by **+0.90 points** in CV and **+1.20 points** on the leaderboard.
- The leaderboard comes in 0.6 to 0.9 points above CV, so the test set is a bit easier than our folds.
- Uploads 4 to 6 tie in CV (0.8227 to 0.8232). Their leaderboard spread (0.8310 to 0.8325) is about 20 test pumps, so **part of the jump to rank 8 is luck** of which file suited the test set. We chose all models by CV only and uploaded the three tied files once each, so we never tuned on the leaderboard.

## Key ideas in plain words

| Term | Meaning here |
| --- | --- |
| **Accuracy** | Share of pumps classified correctly. 0.8325 means about 83 of every 100. |
| **Cross-validation (CV)** | Split the training data into 5 parts; train on 4, test on the 5th, rotate. Every score in this repo uses the same split, `StratifiedKFold(5, shuffle=True, random_state=42)`, so all models can be compared fairly. |
| **Out-of-fold (OOF) predictions** | Each training pump's prediction from the model that did not see it. Ensembles are built from these. |
| **Leaderboard** | DrivenData's score on 14,850 test pumps whose answers we never see. |
| **Random forest / XGBoost / CatBoost** | Three kinds of tree models. A random forest averages many independent trees; XGBoost and CatBoost build trees one after another, each fixing the last one's mistakes. |
| **Feature engineering** | Building new input columns from the raw data, such as "how many pumps are within 1 km". |
| **Label-free feature** | A feature computed without looking at the answers, so it cannot leak the answer into training. |
| **Ensemble** | Combining several models' predicted probabilities, so their different mistakes cancel out. |
| **Hill climbing** | An ensemble method: repeatedly add whichever model most improves accuracy, and count how often each is picked. |
| **Stacking** | An ensemble method: train a small model (here logistic regression) that learns how much to trust each model for each class. |
| **Seeds** | Random starting points. Averaging the same model over several seeds makes it steadier. |
| **Leakage** | When a feature secretly contains the answer. It gives great CV scores that collapse on the real test set. |

---

## Pipeline, step by step

### 1. Load and clean ([`pump.py`](experiments/pump.py))
Train and test are stacked so every label-free transformation is identical for both. Placeholder strings (`"0"`, `"unknown"`, `"none"`, `"-"`, blank) become missing values.

### 2. Fill in missing geography ([`pump.geo_impute`](experiments/pump.py))
Invalid coordinates (longitude 0), `gps_height == 0` and `construction_year == 0` are filled with the mean of valid pumps in the same ward, then district (LGA), then region. Flags record which values were filled. Part I used one median for the whole country.

### 3. Encode categories ([`pump.rich_features`](experiments/pump.py))
Every category keeps all its levels as integer codes (Part I lumped all but the top 20 or 40 into "Other"), and high-cardinality columns get a count column: how many pumps share that value. Dates become year, month, day of year and days since the first record, plus `age = record_year - construction_year`. The random forest goes from 0.8118 to 0.8141 with this alone.

### 4. Describe each pump's neighbourhood ([`classic.py`](experiments/classic.py), feature set `fe3`)
The change that helped most. All of it is label-free.
- **Nearest pumps:** distance to the closest 1, 10, 20 and 50 pumps, pumps within 1 km and 5 km, the neighbours' average age and height, and the share of neighbours that are gravity-fed, dry, never paid for, handpumps, and so on.
- **Category combinations** with counts, e.g. extraction type × waterpoint type, quantity × source.
- **Cleaned names** (funder, installer), coordinates rotated by 15 to 60 degrees, distances to Dar es Salaam and Dodoma, k-means location clusters.

Removing the neighbour statistics costs XGBoost about 0.2 points. 146 columns in total.

### 5. Race three families of models ([`classic.py`](experiments/classic.py), [`lm.py`](experiments/lm.py), [`deep.py`](experiments/deep.py))
Each family was developed separately on the same folds, saving OOF and test probabilities to `experiments/oof/`.

| Family | What it tried | Best CV |
| --- | --- | --- |
| Classic ML | XGBoost, random forest and CatBoost on `fe3` | **0.8186** (XGBoost, 3 seeds) |
| Language-model embeddings | BGE-M3 sentence embeddings of the name columns, used to cluster spelling variants | 0.8166 (CatBoost) |
| Neural networks | MLP with embeddings, 30 seeds, on the Apple GPU | 0.8128 |

Tables: [`RESULTS_classic.md`](experiments/RESULTS_classic.md), [`RESULTS_lm.md`](experiments/RESULTS_lm.md), [`RESULTS_deep.md`](experiments/RESULTS_deep.md); earlier tries (target encoding, label-based neighbour features) in [`RESULTS.md`](experiments/RESULTS.md).

### 6. First ensemble: hill climbing ([`ensemble.py`](experiments/ensemble.py))
From 13 candidates, hill climbing keeps 8 tree models for **0.8228** CV. A second, nested CV scores the blend, so its weights are never tuned on the rows they are scored on. The neural nets get zero weight: they agree with the trees on 93% of pumps and add nothing. Output: `submission_final.csv` (leaderboard 0.8309).

### 7. Copy labels at identical coordinates ([`coordcopy.py`](experiments/coordcopy.py))
138 training pumps share exact coordinates with another training pump. Copying the others' label (when they all agree) is right 138 times out of 138 in leave-one-out. 34 test pumps sit on such spots and 3 predictions change: `submission_final_coordcopy.csv`, leaderboard 0.8311. Applied to every later file too.

### 8. Test the top public solution's ideas ([`push.py`](experiments/push.py))
We rebuilt the main ideas of the best documented public solution on our folds ([`RESULTS_push.md`](experiments/RESULTS_push.md)): its random forest (0.8121), its tuned XGBoost (0.8164), and its neighbour label rates (0.8165, below our 0.8186 without them). None improved the ensemble.

### 9. Things that did not help on the way to the top 10 ([`pseudo.py`](experiments/pseudo.py))
- **Pseudo-labelling**, i.e. adding test pumps the model is very sure about as extra training data, checked fold by fold: XGBoost 0.8179 → 0.8178, random forest 0.8166 → 0.8170. No gain.
- **Near-duplicate copy**: pumps 10 to 200 m apart with the same name, source and type often differ in status, so copying is worse than the model there.

### 10. More seeds and three final blends ([`variants.py`](experiments/variants.py)) → rank 8
- Extra seeds: XGBoost × 6 seeds (**0.8191**, best single model), random forest × 4, one more CatBoost.
- Three ways to combine the same 16-model pool, all with the coordinate copy: hill climbing (0.8227 CV), a plain average of 10 tree models (0.8231), and a **logistic-regression stack** (0.8232). The stack learns, per class, how much to trust each model's log-probabilities. In CV it finds more of the rare "needs repair" pumps than hill climbing (recall 33.0% vs 31.8%) and more broken ones (79.2% vs 78.8%).
- The stack scored **0.8325 on the leaderboard, rank 8**: `submission_seeds_lr.csv`.

### 11. Report and site ([`build_site.py`](experiments/build_site.py), [`report/`](report/))
`build_site.py` writes all results into [`site/index.html`](site/index.html), a single self-contained page on [GitHub Pages](https://cemsarp.github.io/Pump-it-Up-DrivenData/), and draws the report figures.

---

## What worked and what did not

**Worked**
- Label-free neighbourhood features (+0.2 to +0.4 points for the boosters).
- Keeping every category level with count encoding instead of lumping.
- Combining models that make different mistakes (random forest, XGBoost, CatBoost): about +0.4 points over the best single model.
- Averaging seeds and a logistic-regression stack: small in CV, but the stack gave our best leaderboard score.

**Did not help**
- Target encoding and label-based neighbour features: fold noise outweighed the signal.
- Language-model embeddings, neural nets, LightGBM and ExtraTrees.
- The top public solution's ideas, pseudo-labelling and near-duplicate copying.
- "Functional needs repair" stays the hardest class: recall is about 32%, because those pumps look like working ones in the data.

## Could it reach 0.85?

No credible evidence says so, and we checked because 0.85 claims show up online:
- The live #1 is **0.8335**. Our 0.8325 is one point of accuracy per thousand pumps behind.
- The best documented public solution ([mtorreslanda/pump-it-up-water-table](https://github.com/mtorreslanda/pump-it-up-water-table)) scores 0.8304 with 0.8242 CV. Its "0.8501" CatBoost run was never submitted, because its target encoding let each pump see its own label.
- [`leak_demo.py`](experiments/leak_demo.py) reproduces that trap: XGBoost scores 0.8152 CV normally and a fake **0.9426** once target encoding is computed on all training rows before the folds are split.
- The only other route to 0.85+ is looking up the test answers in public Tanzania water point data, which is cheating.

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

`pipeline.sh` rebuilds every model, all ensembles, every submission file (the best is `submission_seeds_lr.csv`), the site data and the report figures. It takes about 3 hours on 16 cores; set `THREADS` to change the core count.

To run one experiment, call its script with the experiment name:

```bash
.venv/bin/python experiments/classic.py xgb_fe3_s3
```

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
│   ├── classic.py             # fe3 neighbourhood features, XGBoost / RF / CatBoost
│   ├── lm.py                  # BGE-M3 name embeddings and clusters
│   ├── deep.py                # neural networks (PyTorch)
│   ├── ensemble.py            # hill-climbing ensemble -> submission_final.csv
│   ├── coordcopy.py           # same-coordinate label copy
│   ├── push.py                # top public solution's ideas, extra seeds
│   ├── pseudo.py              # pseudo-labelling check
│   ├── variants.py            # final blends -> submission_seeds_{lr,mean,hill}.csv
│   ├── ens_eval.py            # compare ensemble candidate sets
│   ├── leak_demo.py           # how a fake 0.94 CV appears from leakage
│   ├── eda.py, build_site.py  # EDA numbers, site data, report figures
│   └── RESULTS*.md, results*.csv, ensemble.json   # every logged score
├── site/index.html            # results site (GitHub Pages)
└── report/                    # Part II LaTeX report, PDF and figures
```

Not committed: the competition CSVs, `submission*.csv` and the probability caches in `experiments/oof/`. `pipeline.sh` recreates them.

## Notes
- All CV numbers are on the 59,400 training rows with the folds above. Leaderboard numbers are from DrivenData uploads on 21 and 22 December 2026.
- Scores within about 0.001 of each other are within noise.
