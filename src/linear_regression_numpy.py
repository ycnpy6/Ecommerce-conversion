import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import (
    check_X_y,
    check_array,
    check_is_fitted
)


class LinearRegressionNumPy(RegressorMixin, BaseEstimator):

    def fit(self, X, y):
        X, y = check_X_y(
            X, y, dtype=np.float64, y_numeric=True
        )

        self.n_features_in_ = X.shape[1]

        x_mean = X.mean(axis=0)
        y_mean = y.mean()

        X_centered = X - x_mean
        y_centered = y - y_mean

        self.coef_ = np.linalg.lstsq(
            X_centered,
            y_centered,
            rcond=None
        )[0]

        self.intercept_ = float(
            y_mean - x_mean @ self.coef_
        )

        return self

    def predict(self, X):
        check_is_fitted(
            self, ["coef_", "intercept_"]
        )

        X = check_array(X, dtype=np.float64)

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of features.")

        return X @ self.coef_ + self.intercept_
