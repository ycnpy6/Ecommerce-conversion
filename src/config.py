"""Shared settings for the whole project. Change a value here, never in a notebook."""
from pathlib import Path

# Paths are relative to the project root, so the code works on every teammate's machine.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "online_shoppers_intention.csv"
SPLIT_CSV = DATA_DIR / "split_indices.csv"
FIGURES_DIR = ROOT / "results" / "figures"
# Optional feature-engineering file. If it exists, the pipeline uses it (V2); otherwise V1.
FEATURE_FILE = ROOT / "src" / "feature_engineering.py"

# Same seed everywhere so every split, fold and model is reproducible.
SEED = 42
TEST_SIZE = 0.2
N_SPLITS = 5

# 125 rows are exact copies of other rows; see results/validation_notes.md.
DROP_DUPLICATES = True

# Targets.
TARGET_REG = "Administrative_Duration"
TARGET_CLF = "Revenue"

# Columns that must never be in X, with the reason for each.
EXCLUDED = {
    "Administrative_Duration": "regression target (y_reg)",
    "Revenue": "classification target (y_clf)",
    "PageValues": "may reflect the purchase itself (value of pages seen before a transaction): leakage risk",
    "row_id": "row identifier, carries no information about the visit",
}

NUMERIC = [
    "Administrative", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "SpecialDay",
]
# Integer codes (OperatingSystems, Browser, Region, TrafficType) are labels, not quantities,
# so they are one-hot encoded instead of scaled.
CATEGORICAL = [
    "Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType",
]
BINARY = ["Weekend"]
