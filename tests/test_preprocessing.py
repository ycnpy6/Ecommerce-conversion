"""Tests for the shared data contract and pipeline. Run from the project root: python -m pytest"""
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.utils.validation import check_is_fitted

from src import config, preprocessing
from src.preprocessing import check_no_leakage, get_data, make_cv, make_pipeline, make_preprocessor


@pytest.fixture(scope="module")
def data():
    return get_data()


# --- Data contract ---------------------------------------------------------

def test_split_sizes(data):
    X_train, X_test, *_ = data
    assert (len(X_train), len(X_test)) == (9764, 2441)


def test_no_excluded_column_in_X(data):
    X_train, X_test, *_ = data
    for X in (X_train, X_test):
        assert not set(config.EXCLUDED) & set(X.columns)
    assert list(X_test.columns) == list(X_train.columns)


def test_check_no_leakage_raises(data):
    X_train, *_ = data
    with pytest.raises(ValueError, match="PageValues"):
        check_no_leakage(X_train.assign(PageValues=0.0))


def test_train_and_test_are_disjoint(data):
    X_train, X_test, *_ = data
    assert X_train.index.intersection(X_test.index).empty


def test_X_and_y_indices_match(data):
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = data
    assert X_train.index.equals(y_reg_train.index) and X_train.index.equals(y_clf_train.index)
    assert X_test.index.equals(y_reg_test.index) and X_test.index.equals(y_clf_test.index)


def test_no_identical_full_row_in_train_and_test(data):
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = data
    train = X_train.assign(y_reg=y_reg_train, y_clf=y_clf_train)
    test = X_test.assign(y_reg=y_reg_test, y_clf=y_clf_test)
    # An inner merge on every column finds rows that are identical in both sets.
    assert len(train.merge(test, how="inner")) == 0


# --- Pipeline ----------------------------------------------------------------

def test_scaler_means_come_from_train_only(data):
    X_train, X_test, *_ = data
    prep = make_preprocessor().fit(X_train)
    scaler_means = prep.named_transformers_["num"].mean_
    np.testing.assert_allclose(scaler_means, X_train[config.NUMERIC].mean().to_numpy())
    all_means = pd.concat([X_train, X_test])[config.NUMERIC].mean().to_numpy()
    assert not np.allclose(scaler_means, all_means)  # would be equal if test rows had been used


def test_pipelines_are_unfitted_and_separate():
    model = LinearRegression()
    p1, p2 = make_pipeline(model), make_pipeline(model)
    assert list(p1.named_steps) == ["features", "prep", "pca", "model"]
    for step in ("prep", "model"):
        with pytest.raises(NotFittedError):
            check_is_fitted(p1.named_steps[step])
        assert p1.named_steps[step] is not p2.named_steps[step]
    assert p1.named_steps["model"] is not model  # the caller's model is never fitted by accident


def test_unseen_category_does_not_crash(data):
    X_train, X_test, y_reg_train, *_ = data
    pipe = make_pipeline(LinearRegression()).fit(X_train, y_reg_train)
    odd = X_test.head(3).copy()
    odd["Month"] = "NotAMonth"
    odd["TrafficType"] = 999
    assert np.isfinite(pipe.predict(odd)).all()
    month_cols = [c for c in pipe[:-1].transform(odd).columns if c.startswith("cat__Month_")]
    assert (pipe[:-1].transform(odd)[month_cols] == 0).all().all()  # unknown -> all zeros


def test_make_cv():
    assert make_cv("regression").__class__.__name__ == "KFold"
    assert make_cv("classification").__class__.__name__ == "StratifiedKFold"
    assert make_cv("classification").n_splits == 5
    with pytest.raises(ValueError):
        make_cv("clustering")


def test_two_runs_give_identical_scores(data):
    X_train, _, _, _, y_clf_train, _ = data
    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    run1 = cross_val_score(make_pipeline(model), X_train, y_clf_train, cv=make_cv("classification"), scoring="roc_auc")
    run2 = cross_val_score(make_pipeline(model), X_train, y_clf_train, cv=make_cv("classification"), scoring="roc_auc")
    np.testing.assert_array_equal(run1, run2)


# --- Feature engineering slot (V1 / V2) -----------------------------------

def fake_add_features(X):
    X["pages_total"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]
    return X


class FakeFeatureModule:
    add_features = staticmethod(fake_add_features)
    NEW_FEATURES = ["pages_total"]


def test_v1_when_no_feature_file(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "FEATURE_FILE", tmp_path / "missing.py")
    assert make_pipeline(LinearRegression()).named_steps["features"] == "passthrough"


def test_fake_add_features_with_one_new_column(monkeypatch, data):
    X_train, X_test, y_reg_train, *_ = data
    monkeypatch.setattr(preprocessing, "get_feature_module", lambda: FakeFeatureModule)
    pipe = make_pipeline(LinearRegression()).fit(X_train, y_reg_train)
    names = list(pipe.named_steps["prep"].get_feature_names_out())
    assert "num__pages_total" in names          # the new column went through the scaler
    assert len(names) == 72                       # 71 + 1
    assert len(pipe.predict(X_test)) == len(X_test)
    assert "pages_total" not in X_train.columns   # the caller's X is not modified


def test_real_feature_file_is_loaded(monkeypatch, tmp_path, data):
    # Same as V2, but with a file written in a temporary folder (never in src/, which is Rania's).
    good = tmp_path / "feature_engineering.py"
    good.write_text(
        'NEW_FEATURES = ["pages_total"]\n'
        "def add_features(X):\n"
        '    X["pages_total"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]\n'
        "    return X\n"
    )
    monkeypatch.setattr(config, "FEATURE_FILE", good)
    X_train, _, y_reg_train, *_ = data
    pipe = make_pipeline(LinearRegression()).fit(X_train, y_reg_train)
    assert "num__pages_total" in pipe.named_steps["prep"].get_feature_names_out()


def test_broken_add_features_is_rejected(monkeypatch, data):
    X_train, _, y_reg_train, *_ = data

    class DropsRows:
        add_features = staticmethod(lambda X: X.iloc[:-1])
        NEW_FEATURES = []

    monkeypatch.setattr(preprocessing, "get_feature_module", lambda: DropsRows)
    with pytest.raises(ValueError, match="same rows"):
        make_pipeline(LinearRegression()).fit(X_train, y_reg_train)


def test_broken_feature_file_raises_instead_of_falling_back_to_v1(monkeypatch, tmp_path):
    broken = tmp_path / "feature_engineering.py"
    broken.write_text("def add_features(X):\n    return X +\n")  # syntax error
    monkeypatch.setattr(config, "FEATURE_FILE", broken)
    with pytest.raises(SyntaxError):
        make_pipeline(LinearRegression())
