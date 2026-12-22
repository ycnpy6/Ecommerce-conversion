# Project 7: E-commerce Conversion and Visit Duration

> Work in progress: usage examples and decisions log are added in Phase 2.

**Teammates: start with [docs/TEAM_GUIDE.md](docs/TEAM_GUIDE.md)** (Colab setup, branches, how to commit).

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

All paths are relative to the project root (`src/config.py`), so the code runs unchanged on Windows, Mac and Colab.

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
