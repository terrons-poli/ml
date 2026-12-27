import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


class TwoStepClassifier(ClassifierMixin, BaseEstimator):
    """Detect attacks, then predict their type from pandas flow data."""

    def __init__(self, first: Pipeline, second: Pipeline):
        self.first = first
        self.second = second

    def fit(self, X, y):
        attack_rows = y.ne("benign")
        self.first_pipeline_ = clone(self.first).fit(X, attack_rows.astype(int))
        self.second_pipeline_ = clone(self.second).fit(
            X.loc[attack_rows], y.loc[attack_rows]
        )

        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        check_is_fitted(self)
        attack_rows: np.ndarray = self.first_pipeline_.predict(X) == 1
        labels = np.full(len(X), "benign", dtype=object)

        if attack_rows.any():
            labels[attack_rows] = self.second_pipeline_.predict(X.loc[attack_rows])

        return labels
