# Project 7: E-commerce Conversion and Visit Duration

Master 1 Machine Learning group project. One shared dataset, one fixed split and one shared
preprocessing pipeline for three tasks:

| Task | Owner | Target | Notebook |
|---|---|---|---|
| Preprocessing, EDA, shared pipeline | Yacine | - | `notebooks/01_preprocessing_eda.ipynb` |
| Regression | Manel | `y_reg` = `Administrative_Duration` (seconds) | `notebooks/02_regression.ipynb` |
| Classification | Rania | `y_clf` = `Revenue` (0/1) | `notebooks/03_classification.ipynb` |
| Clustering and PCA | Houssam | none (unsupervised) | `notebooks/04_clustering_pca.ipynb` |

**Teammates: start with [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md)** (Colab setup, branches, how to commit),
then read [Usage](#usage-cross-validate-a-model-in-5-minutes) below.

## Final results (delivered version, V1)

All numbers come from the committed notebook outputs. Model choices were made with 5-fold cross-validation on the
training set; the test set was used once at the end. Full status and known issues: `results/integration_report.md`.

| Task | Notebook | Selected model | Cross-validation (train) | Test set |
|---|---|---|---|---|
| Regression (`Administrative_Duration`, s) | 02, Manel | NumPy least squares + PCA 95% | RMSE 137.7 +/- 13.0, MAE 61.6, R2 0.409 (dummy mean RMSE 179.2) | RMSE 131.4, MAE 58.4, R2 0.397 (dummy RMSE 169.2) |
| Classification (`Revenue`) | 03, Rania | Random Forest, balanced, depth 10, no PCA | F1 0.422, ROC-AUC 0.776 (dummy F1 0) | F1 0.409, recall 0.657, precision 0.297, ROC-AUC 0.753 * |
| Clustering | 04, Houssam | K-Means, k = 3, on PCA (27 components, 95.0% of variance) | silhouette 0.331 +/- 0.007, stability ARI 0.918 | not evaluated on the test set |

\* Notebook 03 uses **its own split** of the raw data (duplicates kept), not `data/split_indices.csv`, so its test
rows differ from the other tasks; its outputs were produced with scikit-learn 1.6.1 (with the pinned 1.10.0: test
F1 0.395). Clustering groups have purchase rates of 0.5%, 28.7% and 15.3% (NMI with `Revenue` 0.033).
Manel's NumPy regression gives the same predictions as scikit-learn's `LinearRegression` (largest gap 1.4e-12);
523 of 2,441 test predictions are negative (reported, not clipped).

## Setup

### Google Colab (recommended for the team)
1. Accept the collaborator invitation and create your branch on GitHub (guide, section 1).
2. First time: open the template
   [00_colab_setup_check.ipynb in Colab](https://colab.research.google.com/github/ycnpy6/Ecommerce-conversion/blob/main/notebooks/00_colab_setup_check.ipynb),
   run all, then **Save a copy in GitHub** on your branch as your own notebook (guide, section 1.4).
   Afterwards: **File > Open notebook > GitHub tab**, `ycnpy6/Ecommerce-conversion`, your branch, your notebook.
3. Run the first cell (the setup cell). On Colab it clones this repository, installs `requirements.txt`
   and moves into the project folder. Set `BRANCH` in that cell to your branch name.
4. If it prints `Click Runtime > Restart session`, do it and run the setup cell again (normal on a new session).
5. Save your notebook with **File > Save a copy in GitHub**, on your branch, never on `main`.

The full setup cell and step-by-step instructions are in the [team guide](docs/TEAM_GUIDE.md).
Tested on Colab on 2026-12-22 (Python 3.13.18): all checks of `00_colab_setup_check.ipynb` pass.

### Local machine
Requires Python 3.12+ (tested with Python 3.14.7 on Windows 11).
```bash
git clone https://github.com/ycnpy6/Ecommerce-conversion.git
cd Ecommerce-conversion
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements-local.txt
jupyter notebook
```
`requirements.txt` holds the libraries (installed on Colab too); `requirements-local.txt` adds Jupyter,
which must not be installed on Colab because Colab has its own.
Activate the virtual environment before starting Jupyter, otherwise another Python installation may run the notebook.

All paths are relative to the project root (`src/config.py`), so the code runs unchanged on Windows, Mac and Colab.

## How to run

| What | Command (from the project root) |
|---|---|
| Tests | `python -m pytest` (on Colab: `!python -m pytest -q` after the setup cell) |
| A notebook from top to bottom | `jupyter nbconvert --to notebook --execute notebooks/<name>.ipynb --output-dir <folder>` |
| Check the environment | run `notebooks/00_colab_setup_check.ipynb` |
| Audit, EDA and pipeline demo | run `notebooks/01_preprocessing_eda.ipynb` (about 1 minute; writes `results/figures/*.png` and `results/data_dictionary.md`) |
| The three tasks | run `notebooks/02_regression.ipynb` (about 1 min), `03_classification.ipynb` (about 10 min) and `04_clustering_pca.ipynb` (about 2 min). On a local machine the last cell of notebook 02 fails (it downloads a ZIP on Colab only); all results are produced before it. |

## Project layout

```
data/online_shoppers_intention.csv   raw data, never modified
data/split_indices.csv               fixed split: row_id, split (train/test)
src/config.py                        paths, seed, column lists, excluded columns (with reasons)
src/preprocessing.py                 get_data, make_pipeline, make_cv, ...
src/linear_regression_numpy.py       (Manel)
src/pca_utils.py                     (Houssam)
notebooks/                           00 setup check, 01 EDA, 02-04 one per task
02_regression.ipynb                  (root) Manel's earlier draft, superseded by notebooks/02_regression.ipynb
tests/test_preprocessing.py          contract and pipeline tests
docs/TEAM_GUIDE.md                   Colab and GitHub guide
results/figures/                     fig01-fig09: EDA figures made by notebook 01;
                                     confusion_matrix, roc_curve, ...: made by notebook 03 (Rania)
results/*.csv                        classification tables made by notebook 03 (Rania)
results/data_dictionary.md           meaning, type, role and range of every column
results/validation_notes.md          split, CV, exclusions, duplicates, limits, open questions
results/integration_report.md        Phase 4: status of each teammate's delivery and what to fix
```

## The common contract (all three tasks)

- `y_reg = Administrative_Duration`, `y_clf = Revenue` as 0/1.
- `X` never contains `Administrative_Duration`, `Revenue`, `PageValues` or `row_id`, nor any feature computed from them.
  The reasons are in `config.EXCLUDED`; `check_no_leakage(X)` raises an error if one is present.
- `X`, `y_reg` and `y_clf` share the same index (`row_id` = position of the row in the raw CSV).
- Every modelling choice (model, hyperparameters, number of components...) is made with cross-validation
  on the **training set** (`make_cv`). The test set is used **once**, at the end, for the final score.
- Never save a scaled or encoded CSV: scaling and encoding are learned inside the pipeline, on training folds only.

### What `make_pipeline(model, pca="passthrough")` contains

| Step | V1 (now) | V2 (if `src/feature_engineering.py` exists) |
|---|---|---|
| `features` | does nothing | adds Rania's `NEW_FEATURES` |
| `prep` | `StandardScaler` on 8 numeric columns, `OneHotEncoder(handle_unknown="ignore")` on 6 categorical columns, `Weekend` unchanged: **71 columns** | same, the new columns are scaled too |
| `pca` | nothing, or the PCA you pass | same |
| `model` | a fresh copy (`clone`) of the model you pass | same |

The pipeline is returned **unfitted**: you fit it yourself, inside cross-validation or on the training set.
The output keeps column names (`num__ExitRates`, `cat__Month_Nov`, ...):
`pipe.named_steps["prep"].get_feature_names_out()`.

## Usage: cross-validate a model in 5 minutes

All examples run as they are, after the setup cell.

### Everyone: load the data

```python
from src.preprocessing import get_data, make_pipeline, make_cv

X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = get_data()
print(X_train.shape, X_test.shape)   # (9764, 15) (2441, 15)
```

### Manel: regression

```python
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_validate

scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}
scores = cross_validate(make_pipeline(LinearRegression()), X_train, y_reg_train,
                        cv=make_cv("regression"), scoring=scoring)
print("R2", scores["test_r2"].mean(), "MAE", -scores["test_mae"].mean(), "RMSE", -scores["test_rmse"].mean())
```

Your numpy model can go in the same pipeline if it follows the scikit-learn interface:
inherit from `BaseEstimator` and `RegressorMixin` (needed by `clone` and for `.score`), store the constructor
arguments unchanged, and have `fit(X, y)` return `self`. The pipeline gives it a pandas DataFrame,
so convert with `np.asarray`:

```python
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

class MyRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=0.0):
        self.alpha = alpha                      # store arguments unchanged (clone needs it)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.mean_ = y.mean()                   # placeholder: your numpy training goes here
        return self                             # fit must return self

    def predict(self, X):
        return np.full(len(X), self.mean_)      # placeholder: your numpy prediction goes here

scores = cross_validate(make_pipeline(MyRegressor()), X_train, y_reg_train,
                        cv=make_cv("regression"), scoring=scoring)
```
(Interface skeleton only: the placeholder predicts the mean, so R2 is about 0. The real model is Manel's,
in `src/linear_regression_numpy.py`.)

### Rania: classification

```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

model = LogisticRegression(class_weight="balanced", max_iter=2000)
scores = cross_validate(make_pipeline(model), X_train, y_clf_train,
                        cv=make_cv("classification"), scoring=["f1", "roc_auc"])
print("F1", scores["test_f1"].mean(), "ROC-AUC", scores["test_roc_auc"].mean())
```

**Feature engineering (V2).** Create `src/feature_engineering.py` with exactly this interface;
`make_pipeline` then uses it automatically for the whole team:

```python
NEW_FEATURES = ["pages_total"]          # names of the columns you add, all numeric

def add_features(X):
    """Receives X WITHOUT targets or excluded columns. Return the same rows and index, plus NEW_FEATURES."""
    X = X.copy()
    X["pages_total"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]
    return X
```

Rules, checked automatically when the pipeline runs (a clear error is raised otherwise):
same rows and same index as `X`; all original columns kept; exactly the columns in `NEW_FEATURES` added,
all numeric (they go through the scaler); no excluded column. If the file exists but has an error,
the error is shown: the pipeline never silently falls back to V1.
Because `add_features` runs inside the pipeline, statistics it needs are recomputed on each fold;
avoid features that use other rows (for example a mean over the whole dataset).

### Houssam: clustering and PCA

```python
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

pipe = make_pipeline(KMeans(n_clusters=3, n_init=10, random_state=42),
                     pca=PCA(n_components=0.95, svd_solver="full"))
pipe.fit(X_train)
labels = pipe.named_steps["model"].labels_
Z = pipe[:-1].transform(X_train)                # data after prep and PCA (27 components)
print("components:", pipe.named_steps["pca"].n_components_, "silhouette:", silhouette_score(Z, labels))

# The targets are NOT used to build clusters, only to describe them afterwards:
print(y_clf_train.groupby(labels).mean())       # purchase rate per cluster
```
Your own PCA in `src/pca_utils.py` can replace `PCA(...)` in `pca=` if it has `fit(X)` returning `self`
and `transform(X)`, and inherits from `BaseEstimator` and `TransformerMixin`.

## Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-12-22 | Drop the 125 exact duplicate rows (keep the first) | All are 1-page bounce visits; with them, 29 test rows had an identical copy in train (optimistic scores). Cost: about 1% of rows. |
| 2026-12-22 | Fixed stratified 80/20 split saved in `data/split_indices.csv` (seed 42) | Same test rows for all tasks; stratified keeps ~15.6% buyers in both sets. |
| 2026-12-22 | Exclude `PageValues` from X | It may reflect the purchase itself (leakage). |
| 2026-12-22 | No imputer | 0 missing values in the data. |
| 2026-12-22 | `OneHotEncoder(handle_unknown="ignore")`, integer codes treated as categories | `TrafficType` 12 appears only in the test set; codes are labels, not quantities. |
| 2026-12-22 | **V1**: the `features` step does nothing | `src/feature_engineering.py` not delivered yet. |
| 2026-12-25 | **Final version is V1**; Rania's `src/feature_engineering.py` left out | It defines only a `SessionFeatures` class, not `add_features` / `NEW_FEATURES`, so every `make_pipeline` call failed. Tested in a scratch copy, her 4 features change F1 / R2 by less than one fold standard deviation (`results/validation_notes.md`, section 6). |
| 2026-12-22 | Keep outliers and long durations; no log transform in the shared pipeline | Extremes are plausible visits; a transform is a modelling choice each task owner can test with CV. |
| 2026-12-25 | `Administrative` kept as a regression feature (not re-tested without it: no time left) | `Administrative = 0` always gives `Administrative_Duration = 0`, so part of R2 is almost mechanical. Stated as a limit in `results/validation_notes.md`, section 5.1. |

### Reference cross-validation results (train only, V1, 5 folds)

Measured on 2026-12-22 with the versions in `requirements.txt`. Not tuned; use them to check your setup.

| Model | no PCA | PCA 95% (27 components) |
|---|---|---|
| DummyRegressor (mean) | R2 -0.001, MAE 99.5, RMSE 179.2 | same |
| LinearRegression | R2 0.406, MAE 62.1, RMSE 138.0 | R2 0.409, MAE 61.6, RMSE 137.7 |
| DummyClassifier (stratified) | F1 0.136, ROC-AUC 0.487 | same |
| LogisticRegression (balanced) | F1 0.387, ROC-AUC 0.744 | F1 0.386, ROC-AUC 0.743 |

## Data

| Item | Value |
|---|---|
| Dataset | UCI Machine Learning Repository, dataset 468, "Online Shoppers Purchasing Intention" |
| Source used | https://archive.ics.uci.edu/static/public/468/online+shoppers+purchasing+intention+dataset.zip (downloaded 2026-12-22) |
| File | `data/online_shoppers_intention.csv` (raw, never modified) |
| SHA-256 | `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9` |
| Shape | 12,330 rows x 18 columns, 0 missing values, 125 duplicate rows |

`data/split_indices.csv` (columns `row_id`, `split`) is the fixed train/test split:
9,764 train and 2,441 test rows after dropping duplicates. Never recompute it; load it with `get_data()`.
