# Project 7: E-commerce Conversion and Visit Duration

> Work in progress: setup, usage examples and decisions log are added in Phase 2.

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
