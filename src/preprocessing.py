"""Loading, cleaning, splitting and the shared pipeline. Every teammate gets data through get_data()."""
import importlib.util

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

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


def check_no_leakage(X):
    """Stop immediately if a target or an excluded column is in the features."""
    found = [col for col in config.EXCLUDED if col in X.columns]
    if found:
        reasons = "; ".join(f"{col}: {config.EXCLUDED[col]}" for col in found)
        raise ValueError(f"Excluded column(s) found in X -> {reasons}")


def get_data():
    """Return X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test from the SAVED split."""
    df = clean(load_raw())
    split = pd.read_csv(config.SPLIT_CSV, index_col="row_id")["split"]
    # The saved split must describe exactly the cleaned rows; otherwise someone changed the data or the cleaning.
    if not split.index.sort_values().equals(df.index.sort_values()):
        raise ValueError("split_indices.csv does not match the cleaned data. Do not recompute the split; ask Yacine.")

    X = df.drop(columns=[col for col in config.EXCLUDED if col in df.columns])
    check_no_leakage(X)
    y_reg = df[config.TARGET_REG]
    y_clf = df[config.TARGET_CLF]

    # .loc with the same ids keeps X and both targets aligned on row_id.
    train_ids = split.index[split == "train"]
    test_ids = split.index[split == "test"]
    return (X.loc[train_ids], X.loc[test_ids],
            y_reg.loc[train_ids], y_reg.loc[test_ids],
            y_clf.loc[train_ids], y_clf.loc[test_ids])


def get_feature_module():
    """V1: no feature file -> None. V2: load Rania's file; if it is broken the error is raised, never hidden."""
    if not config.FEATURE_FILE.exists():
        return None
    spec = importlib.util.spec_from_file_location("feature_engineering", config.FEATURE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # a syntax or import error in the file stops here, on purpose
    for name in ["add_features", "NEW_FEATURES"]:
        if not hasattr(module, name):
            raise AttributeError(f"{config.FEATURE_FILE.name} must define {name}.")
    return module


def checked_add_features(X, add_features, new_features):
    """Run add_features and check the V2 contract, so a mistake fails loudly instead of corrupting results."""
    out = add_features(X.copy())  # a copy, so add_features cannot change the caller's X
    if not isinstance(out, pd.DataFrame) or not out.index.equals(X.index):
        raise ValueError("add_features must return a DataFrame with the same rows and index as X.")
    expected = list(X.columns) + list(new_features)
    if sorted(out.columns) != sorted(expected):
        raise ValueError(f"add_features must keep all columns of X and add exactly NEW_FEATURES={list(new_features)}.")
    check_no_leakage(out)
    not_numeric = [col for col in new_features if not pd.api.types.is_numeric_dtype(out[col])]
    if not_numeric:
        raise ValueError(f"New features must be numeric (they go through the scaler): {not_numeric}")
    return out


def make_feature_step():
    """The "features" step: does nothing in V1, adds Rania's features in V2."""
    module = get_feature_module()
    if module is None:
        return "passthrough", []
    step = FunctionTransformer(
        checked_add_features,
        kw_args={"add_features": module.add_features, "new_features": list(module.NEW_FEATURES)},
    )
    return step, list(module.NEW_FEATURES)


def make_preprocessor(new_features=()):
    """New, unfitted ColumnTransformer. No imputer: the data has 0 missing values."""
    return ColumnTransformer([
        # Scaling puts durations (seconds) and rates (0-0.2) on the same scale for linear models and PCA.
        ("num", StandardScaler(), config.NUMERIC + list(new_features)),
        # handle_unknown="ignore": a category never seen in training becomes all zeros instead of crashing.
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), config.CATEGORICAL),
        # Weekend is already 0/1.
        ("bin", "passthrough", config.BINARY),
    ])


def make_pipeline(model, pca="passthrough"):
    """New, unfitted Pipeline: features -> prep -> pca -> model. Fitted only inside CV or on train."""
    features, new_features = make_feature_step()
    # clone() gives fresh, unfitted copies, so two pipelines never share a model.
    pca = pca if pca == "passthrough" else clone(pca)
    pipe = Pipeline([
        ("features", features),
        ("prep", make_preprocessor(new_features)),
        ("pca", pca),
        ("model", clone(model)),
    ])
    # pandas output keeps the column names, e.g. "num__ExitRates", "cat__Month_Nov".
    return pipe.set_output(transform="pandas")


def make_cv(task):
    """5 shuffled folds, seed 42. Stratified for classification to keep ~15.5% buyers in every fold."""
    if task == "regression":
        return KFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.SEED)
    if task == "classification":
        return StratifiedKFold(n_splits=config.N_SPLITS, shuffle=True, random_state=config.SEED)
    raise ValueError('task must be "regression" or "classification"')
