# Integration report (Phase 4)

Status of each teammate's delivery, checked by Yacine. Errors are reported to their authors;
nobody else edits their files. Last updated: 2026-12-25.

## How deliveries are checked
1. Merge `main` and the teammate's branch in a **temporary clone** (nothing is pushed).
2. Run `python -m pytest` (the shared contract must still hold).
3. Plug the teammate's code into `make_pipeline` / `get_data` / `make_cv` and cross-validate on the **training set**.
4. Run the teammate's notebook from top to bottom on a fresh kernel, in a clean virtual environment
   built only from `requirements-local.txt`.

## Status

| Teammate | Branch | Delivered | Status |
|---|---|---|---|
| Manel | `manel`, PR #1 (commit `430d535`) | `src/linear_regression_numpy.py`, `notebooks/02_regression.ipynb` | **Merged as delivered** (local merge `3a0169e`, 25 Dec) |
| Rania | `rania`, PR #4 (commit `eb40ea7`) | `notebooks/03_classification.ipynb`, results CSVs and figures | **Merged as delivered, without `src/feature_engineering.py`** (local merge `2ee7cb9`, 25 Dec) |
| Houssam | `houssam`, PR #2 (commit `ea91d76`) | `src/pca_utils.py`, `notebooks/04_clustering_pca.ipynb` | **Merged as delivered** (`a7b35da`, 23 Dec) |

## Delivered version (2026-12-25)

No further fixes were possible before the deadline, so every teammate's work is merged **as delivered, without
editing their files**. The only exception: Rania's `src/feature_engineering.py` was **not included**, because it
defines only a `SessionFeatures` class, not `NEW_FEATURES` / `add_features`, and made `make_pipeline` raise for every
notebook (3 of 16 tests failed). The project is therefore frozen on **V1** (see `validation_notes.md`, section 6).
The to-do lists below are kept as the record of known issues.

**Clean-environment run of the delivered version** (fresh clone of commit `2ee7cb9` + new virtual environment from
`requirements-local.txt` only, Python 3.14.7, each notebook run top to bottom on a fresh kernel):

| Check | Result |
|---|---|
| `python -m pytest` | 16 passed |
| `00_colab_setup_check` | 0 errors (20 s) |
| `01_preprocessing_eda` | 0 errors (46 s); all printed numbers identical to the committed outputs; figures fig01-fig09 unchanged |
| `02_regression` (Manel) | cells 0-26 OK (44 s), same results as committed (CV RMSE 137.672, test RMSE 131.434); **cell 27 fails outside Colab** (`No module named 'google'`, file download) |
| `03_classification` (Rania) | 0 errors (593 s), but **numbers differ from the committed run** (see below) |
| `04_clustering_pca` (Houssam) | 0 errors (130 s); same results as committed (K-Means k = 3 on PCA, groups 738 / 1,059 / 7,967) |

**Known issues in the delivered version** (not fixed, owners could not change their files in time):

| Notebook | Issue | Effect |
|---|---|---|
| 02 Manel | last cell imports `google.colab` | the notebook ends with an error outside Colab; all results are produced before it |
| 02 Manel | stray older copy `02_regression.ipynb` at the repository root | confusing; the deliverable is `notebooks/02_regression.ipynb` |
| 02 Manel | `Administrative` not tested with / without | part of R2 is almost mechanical (`validation_notes.md`, 5.1) |
| 03 Rania | **own split** of the raw CSV (125 duplicates kept, 9,864 / 2,466 rows) instead of `get_data()` | classification test scores are not on the same test rows as regression and clustering, and 29 of her 2,466 test rows have an identical copy in train (checked by re-creating her split) |
| 03 Rania | committed outputs and `results/*.csv` come from Colab with scikit-learn 1.6.1, not the pinned 1.10.0 | with the pinned versions: selected Random Forest CV F1 0.418 and test F1 0.395, recall 0.696, precision 0.276 (committed: 0.422 / 0.409, 0.657, 0.297); 104 `FutureWarning` messages (`C` deprecated in `LogisticRegression`) |
| 03 Rania | permutation importance computed on the test set | the test set is used twice (score + importance) |
| 03 Rania | when run from `notebooks/`, writes `notebooks/src/feature_engineering.py`, `notebooks/sample/` and a ZIP | ignored by `.gitignore`; does not affect the shared pipeline |
| 04 Houssam | markdown in French; imports `scipy` and `threadpoolctl` (installed with scikit-learn, but not in the allowed list); `BRANCH = "houssam"` in the setup cell | no effect on results |

## Clean-environment check of `main` (2026-12-22, commit `6b13300`)

Fresh clone from GitHub + new virtual environment from `requirements-local.txt` only (Python 3.14.7):
`pytest` 16 passed; `00_colab_setup_check.ipynb` and `01_preprocessing_eda.ipynb` ran top to bottom on a fresh
kernel with 0 errors; the 9 regenerated figures are byte-for-byte identical to the committed ones and
`results/data_dictionary.md` is unchanged.

## Manel: regression (re-checked 2026-12-25, branch commit `430d535`)

**Merge with `main`:** no conflicts. **Tests after merge:** 16 passed. Her branch does not contain `main` yet
(its `src/preprocessing.py` is the Phase 1 version without `get_data`), so the notebook only runs once merged.

**Notebook run (fresh kernel, `main` + `manel` merged, `ml-project` kernel):** cells 0-26 run and reproduce her
committed outputs exactly; **cell 27 fails** outside Colab (`ModuleNotFoundError: No module named 'google'`,
`from google.colab import files`). It now uses `get_data()`, `make_pipeline` and `make_cv`, compares 8 models with
5-fold CV on the training set, and evaluates the test set once (CV winner + best dummy).

| Result (V1) | Value |
|---|---|
| CV winner | NumPy OLS + PCA 95%: RMSE 137.67 +/- 13.01, MAE 61.58, R2 0.409 (Dummy mean RMSE 179.15) |
| NumPy vs scikit-learn | identical predictions (max gap 1.4e-12 on fold 1) |
| Random Forest (fixed settings) | RMSE 139.72, best MAE 54.56 |
| Test set (once) | NumPy OLS + PCA: RMSE 131.43, MAE 58.37, R2 0.397; Dummy mean RMSE 169.22 (-22.3%) |
| Negative test predictions | 523 of 2,441, reported without clipping |

**Remaining to do for Manel:**
1. **Delete or guard cell 27** (`from google.colab import files`): wrap it in `if IN_COLAB:` or delete it
   (cell 26 already has the commented version). Otherwise the notebook stops with an error outside Colab.
2. **Update the branch from `main`** (PR page > *Update branch*), then rerun the whole notebook top to bottom once
   (*Runtime > Restart and run all*): the saved execution counts are out of order (8 ... 37).
3. **Delete the stray `02_regression.ipynb` at the repository root.**
4. **Set `BRANCH = "main"`** in the setup cell before the merge.
5. **Translate the "En francais" paragraphs** (sections 5.3, 5.4, 6.1) or remove them: the project language is English.
6. **Save figures to `results/figures/`** instead of a temporary `/tmp/manel_regression_*` folder (deleted with the session).
7. Optional: reuse `make_pca()` from `src/pca_utils.py` (same settings as her local one).
8. Still open (validation notes 5.1): CV with and without `Administrative`.

## Rania: classification (re-checked 2026-12-25, branch commit `3038dac`)

Two commits were also pushed **directly to `main`** on 25 Dec (`02276e3` adds `03_classification.ipynb` at the root,
`cae2d2a` deletes it); their net effect on `main` is zero. Her branch is behind `main` (it does not contain
Houssam's merge); this is not a problem for a merge.

**What improved since 22 Dec:** 28 short cells with markdown; classification only (no regression or clustering);
no `scipy`; models compared with 5-fold stratified CV and `GridSearchCV` on the training set, selection by mean F1;
`class_weight="balanced"` chosen by CV; the test set is used once for the selected model.
Her reported results (her own split, see below): Random Forest (balanced, depth 10) CV F1 0.422,
test F1 0.409, recall 0.657, precision 0.297, ROC-AUC 0.753.

**Her features, checked on the shared split** (scratch copy adapted to the `add_features` contract, not committed;
the contract checks in `make_pipeline` pass; 5-fold CV on the training set):

| Model | V1 | V2 (her 4 features) |
|---|---|---|
| LogisticRegression (balanced) | F1 0.387 +/- 0.004, ROC-AUC 0.744 | F1 0.388 +/- 0.005, ROC-AUC 0.744 |
| RandomForest (100 trees, depth 10, balanced) | F1 0.409 +/- 0.013, ROC-AUC 0.771 | F1 0.417 +/- 0.013, ROC-AUC 0.772 |
| LinearRegression (regression) | R2 0.4058 | R2 0.4063 |

The features are legitimate (built from X only; `NonAdministrativeDuration` leaves out the regression target) but the
gain is small, within about one fold standard deviation.

**PR #4 (checked 2026-12-25 17:00, commit `eb40ea7`).** The notebook is now in `notebooks/` and the figures in
`results/figures/`, but its code still reads the raw CSV and calls `train_test_split` itself (no `get_data`,
`make_pipeline` or `make_cv`). The PR also adds `src/feature_engineering.py` with only the `SessionFeatures` class.
**Merged with `main` in a temporary clone, 3 of the 16 tests fail** and every `make_pipeline` call raises
`AttributeError: feature_engineering.py must define add_features.`: Manel's, Houssam's and Yacine's notebooks
would all stop. The same file was on `main` from 15:27 to 16:53 today (commits `8a0013d` / `000059e`).
Fix: write the file in the contract format below (this exact code passes the checks on the shared split):

```python
import numpy as np

NEW_FEATURES = ["TotalPages", "NonAdministrativeDuration", "ProductPageRatio", "ProductDurationRatio"]

def add_features(X):
    pages = X["Administrative"] + X["Informational"] + X["ProductRelated"]
    duration = X["Informational_Duration"] + X["ProductRelated_Duration"]
    X["TotalPages"] = pages
    X["NonAdministrativeDuration"] = duration
    X["ProductPageRatio"] = X["ProductRelated"].div(pages.replace(0, np.nan)).fillna(0)
    X["ProductDurationRatio"] = X["ProductRelated_Duration"].div(duration.replace(0, np.nan)).fillna(0)
    return X
```

**To do for Rania** (she edits her own files):
1. **Use the shared split**: `X_train, X_test, _, _, y_train, y_test = get_data()`. The notebook reads the raw CSV,
   keeps the 125 duplicates and calls `train_test_split` itself (9,864 / 2,466 rows instead of 9,764 / 2,441), so its
   test set differs from Manel's and Houssam's and contains copies of training rows.
2. **Start with the setup cell** from `notebooks/00_colab_setup_check.ipynb` (`BRANCH = "main"` before merging) instead of
   `locate_csv()` / file upload; move the notebook to `notebooks/03_classification.ipynb`.
3. **Use `make_pipeline(model, pca)` and `make_cv("classification")`** instead of the local `ColumnTransformer` +
   `Pipeline` + `StratifiedKFold`. `GridSearchCV(make_pipeline(model), grid, cv=make_cv("classification"))` works with
   the same `model__C` grid names.
4. **Commit `src/feature_engineering.py`** in the contract format (`NEW_FEATURES` list + `add_features(X)` returning X with
   those columns added; template in the README), instead of the `SessionFeatures` class. The notebook must **not write
   into `src/`**: a `SessionFeatures`-only file there would make `make_pipeline` raise for everybody (no `add_features`).
5. **Permutation importance on the training set** (or CV), not on `X_test`: the test set is used only for the final score.
6. Save figures to `results/figures/` (not `/content/sample/...` and a ZIP).
7. **Push to her branch and open a PR**, never commit directly to `main`.

## Houssam: clustering and PCA (checked 2026-12-23, branch commit `ea91d76`)

**Merge with `main`:** no conflicts (his branch already contains `b923e24`). **Tests after merge:** 16 passed.

**`src/pca_utils.py`:** `make_pca(n_components=0.95)` returns a new unfitted `PCA(svd_solver="full")`, to be passed
to `make_pipeline(model, pca=make_pca())`. Correct and simple.

**Notebook run (fresh kernel, clean merge, `ml-project` kernel):** 16 cells, 0 errors, about 2 min 20 s.
All printed results are identical to the outputs he committed (only the last digits of two floats differ).
It uses `get_data()`, `make_pipeline`, `make_cv` and `config.SEED` / `config.N_SPLITS`; preprocessing and PCA
are fitted inside each training fold; the test-set cell is disabled (`RUN_FINAL_TEST = False`).
Main results (5-fold CV on the training set): K-Means k = 3 on PCA (27 components, 95.04% of the variance),
silhouette 0.331 +/- 0.007, stability ARI 0.918; group sizes 738 / 1,059 / 7,967 with purchase rates
0.54% / 28.71% / 15.29%; NMI with `Revenue` 0.033 (the groups barely match purchases).

**To do for Houssam** (he edits his own files):
1. **Write the notebook in English** (all markdown and labels are in French); the project language is English.
2. **Remove `scipy`** (`linkage`, `fcluster`, `dendrogram`) and **`threadpoolctl`**: only pandas, numpy, scikit-learn,
   matplotlib and seaborn are allowed. Ward is available as `sklearn.cluster.AgglomerativeClustering(linkage="ward")`;
   the dendrogram can be dropped or replaced by a plot of group sizes. `threadpool_limits` can simply be removed.
3. **Set `BRANCH = "main"`** in the setup cell before the merge (it is `"houssam"` now).
4. **Save the figures** in `results/figures/` (e.g. `fig10_...png`) so they can be used in the report.
5. **Decide the final test with the group:** if the clustering is evaluated on the test set, run the last cell once
   (`RUN_FINAL_TEST = True`) and commit the output; otherwise state in the notebook that clustering is only
   described on the training set.

## V2 (not delivered in the contract format)
The V2 contract is checked automatically by `make_pipeline` (see the README); the decisions log and
`validation_notes.md` (section 6) are then updated with the V2 results.
