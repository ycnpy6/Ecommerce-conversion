"""Shared PCA factory for src.preprocessing.make_pipeline."""
from sklearn.decomposition import PCA


def make_pca(n_components=0.95):
    """Return a fresh, unfitted transformer. Fit inside each training fold.

    Example: make_pipeline(model, pca=make_pca()). The shared preprocessor
    supplies dense scaled numeric features and one-hot indicators.
    """
    return PCA(n_components=n_components, svd_solver="full")


create_pca = make_pca
