# Integration report (Phase 4)

Status of each teammate's delivery, checked by Yacine. Errors are reported to their authors;
nobody else edits their files. Last updated: 2026-12-22.

## How deliveries are checked
1. Merge `main` and the teammate's branch in a **temporary clone** (nothing is pushed).
2. Run `python -m pytest` (the shared contract must still hold).
3. Plug the teammate's code into `make_pipeline` / `get_data` / `make_cv` and cross-validate on the **training set**.
4. Run the teammate's notebook from top to bottom on a fresh kernel, in a clean virtual environment
   built only from `requirements-local.txt`.

## Status

| Teammate | Branch | Delivered | Status |
|---|---|---|---|
| Manel | `manel` (4 commits, based on `0b95f77`) | `src/linear_regression_numpy.py`, `notebooks/02_regression.ipynb` | Module **OK**; notebook is a draft that stops at its own integration gate (expected) |
| Rania | none yet | - | Waiting: V2 `src/feature_engineering.py` and `notebooks/03_classification.ipynb` |
| Houssam | `houssam` (no commits) | - | Waiting: `src/pca_utils.py` and `notebooks/04_clustering_pca.ipynb` |

## Clean-environment check of `main` (2026-12-22, commit `6b13300`)

Fresh clone from GitHub + new virtual environment from `requirements-local.txt` only (Python 3.14.7):
`pytest` 16 passed; `00_colab_setup_check.ipynb` and `01_preprocessing_eda.ipynb` ran top to bottom on a fresh
kernel with 0 errors; the 9 regenerated figures are byte-for-byte identical to the committed ones and
`results/data_dictionary.md` is unchanged.

## Manel: regression (checked 2026-12-22, branch commit `012f3c5`)

**Merge with `main`:** no conflicts. **Tests after merge:** 16 passed.

**`LinearRegressionNumPy` inside the shared pipeline** (5-fold CV on the training set, V1):

| Model | no PCA | PCA 95% |
|---|---|---|
| `LinearRegressionNumPy` | R2 0.4058, MAE 62.12, RMSE 138.00 | R2 0.4086, MAE 61.57, RMSE 137.67 |
| scikit-learn `LinearRegression` | R2 0.4058, MAE 62.12, RMSE 138.00 | R2 0.4086, MAE 61.57, RMSE 137.67 |

Largest out-of-fold prediction gap between the two: 1.4e-12. The implementation is correct, including with
the 71 collinear one-hot columns (`lstsq` returns the minimum-norm solution).

**Notebook run (fresh kernel):** stops at cell 8 with
`RuntimeError: Waiting for Yacine: publish get_data() ...` on her branch, and with
`RuntimeError: Integration pending ...` once merged with `main` (the gate always raises at its end).
This is the expected state of a draft written before Phase 2; the cells after it have never been executed.

**To do for Manel** (she edits her own files):
1. **Update the branch from `main`** (PR page > *Update branch*) to get `get_data`, `make_pipeline`, `make_cv`.
2. **Replace the integration gate** (cells 8 and 12) with the shared API, for example:
   `X_train, X_test, y_train, y_test, _, _ = get_data()` and `folds = make_cv("regression")`.
3. **Build models with `make_pipeline(model, pca)`** instead of a local `Pipeline([("prep", make_preprocessor()), ...])`:
   the local version has no `features` step, so Rania's V2 features would silently be missing from the regression.
4. **Delete the stray copy `02_regression.ipynb` at the repository root** (it differs from `notebooks/02_regression.ipynb`).
5. **Remove `from scipy import sparse`**: the project only uses pandas, numpy, scikit-learn, matplotlib and seaborn,
   and the shared encoder already returns dense data (`sparse_output=False`).
6. **Report the negative predictions:** with the shared pipeline, 2,046 of 9,764 out-of-fold predictions (21%) are
   below 0 s. Her notebook already plans to report them without clipping.
7. **Answer the open question** in `results/validation_notes.md` (section 5.1): cross-validate with and without
   `Administrative`, so the group can decide whether to keep it.
8. Minor: the section numbers repeat (two sections 5); the Colab badge cell at the top can be removed.

## Rania and Houssam
Nothing to check yet. When delivered, the same four steps are applied. For Rania, the V2 contract is checked
automatically by `make_pipeline` (see the README); the decisions log and `validation_notes.md` (section 6) are
then updated with the V2 results.
