# Validation notes

How the data is split and validated, what is excluded and why, and the known limits.
All numbers come from `notebooks/01_preprocessing_eda.ipynb` and `tests/test_preprocessing.py`
(versions in `requirements.txt`). Owner: Yacine. Last updated: 2026-12-25.

## 1. Train/test split

| Item | Value |
|---|---|
| Rows used | 12,205 (12,330 raw minus 125 duplicates, see section 4) |
| Method | `train_test_split`, 80/20, stratified on `Revenue`, `random_state=42` |
| Result | 9,764 train / 2,441 test; buyers 15.63% in train, 15.65% in test |
| Storage | `data/split_indices.csv` (`row_id`, `split`), computed **once** by `make_split()` |
| Protection | `make_split()` refuses to overwrite the file; `get_data()` reads it and raises an error if it does not match the cleaned rows exactly |

Why a saved split: the three tasks are evaluated on the same test rows, and nobody can change the test set
by accident (another seed, another cleaning). Why stratified: with only ~15.5% buyers, a random split could
change the buyer share of the test set and bias F1 and ROC-AUC.

**Rule for every notebook:** all choices (model, hyperparameters, features, number of components) are made
with cross-validation on the training set. The test set is used once, at the end, for the final reported score.
Notebook 01 never analyses or evaluates the test set.

## 2. Cross-validation

| Item | Value |
|---|---|
| Regression | `KFold(n_splits=5, shuffle=True, random_state=42)` via `make_cv("regression")` |
| Classification | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` via `make_cv("classification")` |
| What is refitted on each fold | the whole pipeline: features (V2), scaler, one-hot encoder, PCA, model |

Because preprocessing is inside the pipeline, the scaler means, the encoder categories and the PCA axes are
learned from the training part of each fold only (tested by `test_scaler_means_come_from_train_only`).
No scaled or encoded dataset is ever saved.

Reference results on the training set (5 folds, mean ± std, V1, untuned):

| Model | no PCA | PCA 95% (27 components) |
|---|---|---|
| DummyRegressor (mean) | R2 -0.001 ± 0.001, MAE 99.5, RMSE 179.2 | same |
| LinearRegression | R2 0.406 ± 0.050, MAE 62.1 ± 1.9, RMSE 138.0 ± 11.6 | R2 0.409 ± 0.051, MAE 61.6, RMSE 137.7 |
| DummyClassifier (stratified) | F1 0.136 ± 0.011, ROC-AUC 0.487 ± 0.007 | same |
| LogisticRegression (balanced) | F1 0.387 ± 0.004, ROC-AUC 0.744 ± 0.005 | F1 0.386 ± 0.006, ROC-AUC 0.743 ± 0.007 |

Two identical runs give identical scores (`test_two_runs_give_identical_scores`).

## 3. Excluded columns

Defined once in `src/config.py` (`EXCLUDED`) and enforced by `check_no_leakage(X)`, which raises an error
if one of them is in `X`. Features computed from them are forbidden too (V2 `add_features` only receives `X`).

| Column | Reason |
|---|---|
| `Administrative_Duration` | regression target (`y_reg`) |
| `Revenue` | classification target (`y_clf`) |
| `PageValues` | may reflect the purchase itself: on the training set, 56.1% of visits with `PageValues > 0` end with a purchase against 3.9% when it is 0 (Figure 8) |
| `row_id` | identifier (row position in the CSV), carries no information about the visit; kept as the index |

## 4. Duplicates

- The raw file has 125 extra copies (201 rows involved, 76 distinct profiles). All are the same kind of visit:
  1-2 product pages, 0 s everywhere, bounce and exit rates of 0.2, `PageValues` 0, no purchase;
  120 of the 125 copies are returning visitors.
- With a temporary split that keeps them (same settings, not saved), **29 of 2,466 test rows (1.2%)**
  had an identical copy in train.
- **Decision:** drop them, keep the first occurrence (`DROP_DUPLICATES = True`).
  Cost: about 1% of the rows, all quick bounces, which become slightly under-represented.
- Check: `test_no_identical_full_row_in_train_and_test` confirms no full row (features + targets) is in both sets.

## 5. Limits and open questions

### 5.1 `Administrative` almost determines the regression target
On the training set, **`Administrative = 0` always means `Administrative_Duration = 0`** (4,516 visits,
46% of the training set), while only 2.1% of visits with at least one administrative page have 0 s.
The Spearman correlation between the two is **0.94**, and the median duration grows steadily with the
number of pages (Figure 7). So this column strongly helps the regression, almost mechanically: the
duration is accumulated page by page.

Keeping it is legitimate only if the number of administrative pages is known at the moment of prediction.
**Delivered version: it is kept** (no further changes were possible before the deadline). The regression was not re-run without it, so the
reported R2 (about 0.41) includes this almost mechanical part; readers should not interpret it as the predictability
of administrative time from behaviour alone.

### 5.2 No visitor ID: repeated visitors cannot be detected
The data has no visitor or session identifier and no date. 85.5% of training visits are from returning
visitors, so the same person may appear in both train and test. If their visits look alike, test scores may be
slightly optimistic, and we cannot do a split grouped by visitor or a time-based split. The random split
assumes visits are independent.

### 5.3 The prediction moment must be stated
`BounceRates`, `ExitRates`, the page counts and the durations are only fully known **late in the visit**
(at the end of the session). Our models therefore answer: "given a complete visit, did it end in a purchase /
how long was spent on administrative pages?" They do **not** predict a purchase at the start or in the middle
of a visit. Each report must state this prediction moment. In addition, bounce and exit rates are Google
Analytics averages computed over all visitors of each page, possibly including test-period visits.

### 5.4 Other limits
- **Coverage:** one online shop, about one year, no January or April. Unseen months or codes become
  all-zero one-hot columns (`handle_unknown="ignore"`); `TrafficType` 12 appears only in the test set.
- **Zero durations:** 135 visits have administrative pages but 0 s (226 informational, 717 product). The most
  likely cause is that the time on the last page of a visit cannot be measured. Kept as they are.
- **Skew and extremes:** all counts and durations are strongly right-skewed; the target has 47.4% zeros and a
  maximum of 3,399 s. Extremes are plausible and kept; RMSE is therefore much larger than MAE.
- **Rare categories:** several codes have fewer than 5 training visits; their one-hot columns carry little information.
- **Associations are not causality:** the EDA describes the data; it does not show that changing a feature
  would change the purchase or the duration.

## 6. Feature engineering (V1 / V2)

| Version | Status |
|---|---|
| V1 | **Final delivered version.** The `features` step does nothing; 71 columns after encoding. Used by notebooks 01, 02 and 04. |
| V2 | **Not integrated.** Rania's `src/feature_engineering.py` (PR #4) defines only a `SessionFeatures` class, not `NEW_FEATURES` / `add_features`, so `make_pipeline` raised an error for every notebook (3 of 16 tests failed). It was left out of the delivered version (decision of 2026-12-25, no time left for fixes). Contract checked at run time: same rows and index, original columns kept, exactly `NEW_FEATURES` added, numeric, no excluded column. A broken file raises an error; there is no silent fallback to V1. |

Her 4 features (`TotalPages`, `NonAdministrativeDuration`, `ProductPageRatio`, `ProductDurationRatio`) were tested
in a scratch copy adapted to the contract, on the shared split (5-fold CV on the training set):

| Model | V1 | V2 |
|---|---|---|
| LogisticRegression (balanced) | F1 0.387 +/- 0.004, ROC-AUC 0.744 | F1 0.388 +/- 0.005, ROC-AUC 0.744 |
| RandomForest (100 trees, depth 10, balanced) | F1 0.409 +/- 0.013, ROC-AUC 0.771 | F1 0.417 +/- 0.013, ROC-AUC 0.772 |
| LinearRegression (regression) | R2 0.4058 | R2 0.4063 |

The gain is within about one fold standard deviation, so freezing on V1 costs little.

## 7. Automated checks

`python -m pytest` runs 16 tests: split sizes; no excluded column in X; `check_no_leakage` raises;
train and test disjoint; X and y indices match; no identical full row in train and test; scaler means from
train only; pipelines unfitted and separate; unseen category does not crash; `make_cv` types; identical scores
on two runs; V1 without the feature file; a fake and a real `add_features`; a row-dropping `add_features` is
rejected; a broken feature file raises instead of falling back to V1.
