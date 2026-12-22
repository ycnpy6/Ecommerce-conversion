"""Loading, cleaning and splitting. Every teammate gets data through get_data()."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_raw():
    """Read the raw CSV. row_id = original row position, so any row can be traced back."""
    df = pd.read_csv(config.RAW_CSV)
    # row_id is the index, not a column, so it cannot hide duplicates.
    df.index.name = "row_id"
    return df


def clean(df):
    """Booleans to 0/1, then drop exact duplicate rows (keep the first copy)."""
    df = df.copy()
    for col in ["Weekend", "Revenue"]:
        df[col] = df[col].astype(int)
    if config.DROP_DUPLICATES:
        # Compares all 18 columns; the index (row_id) is not part of the comparison.
        df = df[~df.duplicated(keep="first")]
    return df


def make_split(overwrite=False):
    """Run ONCE: stratified 80/20 split, saved so every teammate uses the same rows."""
    if config.SPLIT_CSV.exists() and not overwrite:
        raise FileExistsError(
            f"{config.SPLIT_CSV} already exists. The split is fixed; "
            "pass overwrite=True only if the group agreed to change it."
        )
    df = clean(load_raw())
    # Stratify so train and test keep the same ~15.5% share of buyers.
    train_ids, test_ids = train_test_split(
        df.index, test_size=config.TEST_SIZE,
        stratify=df[config.TARGET_CLF], random_state=config.SEED,
    )
    split = pd.concat([
        pd.DataFrame({"row_id": train_ids, "split": "train"}),
        pd.DataFrame({"row_id": test_ids, "split": "test"}),
    ]).sort_values("row_id")
    split.to_csv(config.SPLIT_CSV, index=False)
    return split
