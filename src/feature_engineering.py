import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class SessionFeatures(BaseEstimator, TransformerMixin):
    """Target-independent, row-wise features; excludes regression-target proxies."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        pages = X['Administrative'] + X['Informational'] + X['ProductRelated']
        duration = X['Informational_Duration'] + X['ProductRelated_Duration']
        X['TotalPages'] = pages
        X['NonAdministrativeDuration'] = duration
        X['ProductPageRatio'] = X['ProductRelated'].div(pages.replace(0, np.nan)).fillna(0)
        X['ProductDurationRatio'] = X['ProductRelated_Duration'].div(duration.replace(0, np.nan)).fillna(0)
        return X
