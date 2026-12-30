"""Reusable preprocessing for flow measurements."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NONNEGATIVE_MEASUREMENT_COLUMNS = (
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Header Length.1",
    "min_seg_size_forward",
    "Fwd_Header_Length",
    "Bwd_Header_Length",
    "Fwd_Header_Length_1",
    "Min_Seg_Size_Forward",
)


class ClipNegativeMeasurements(TransformerMixin, BaseEstimator):
    """Clip invalid header lengths and forward segment sizes to zero."""

    def __init__(
        self,
        *,
        columns=NONNEGATIVE_MEASUREMENT_COLUMNS,
    ):
        self.columns = columns

    def fit(self, X, y=None):
        self.columns_ = X.columns.intersection(self.columns, sort=False)
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        clipped = X.copy()
        clipped[self.columns_] = X[self.columns_].clip(lower=0)
        return clipped


class DropAllZeroColumns(TransformerMixin, BaseEstimator):
    """Learn which measurement columns contain only zeros."""

    def fit(self, X, y=None):
        all_zero = X.min().eq(0) & X.max().eq(0)
        self.dropped_columns_ = X.columns[all_zero].tolist()
        self.retained_columns_ = X.columns[~all_zero].tolist()
        return self

    def transform(self, X):
        check_is_fitted(self, "retained_columns_")
        return X.loc[:, self.retained_columns_]


class SpearmanFilter(TransformerMixin, BaseEstimator):
    """Drop later measurements that strongly correlate with retained ones."""

    def __init__(self, *, threshold=0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        correlations = X.corr(method="spearman")
        retained = []
        removed = []

        for feature in X.columns:
            matches = correlations.loc[retained, feature].abs()
            matches = matches[matches > self.threshold]
            if matches.empty:
                retained.append(feature)
            else:
                representative = matches.idxmax()
                removed.append(
                    {
                        "Removed feature": feature,
                        "Retained feature": representative,
                        "Absolute Spearman correlation": matches[representative],
                    }
                )

        self.retained_columns_ = retained
        self.removals_ = pd.DataFrame(
            removed,
            columns=[
                "Removed feature",
                "Retained feature",
                "Absolute Spearman correlation",
            ],
        )
        return self

    def transform(self, X):
        check_is_fitted(self, "retained_columns_")
        return X.loc[:, self.retained_columns_]


def name_pca_components(scores):
    """Name PCA scores while keeping their input row index."""
    names = [f"PC{i}" for i in range(1, scores.shape[1] + 1)]
    return scores.set_axis(names, axis="columns")


def signed_log(values):
    """Compress large magnitudes while preserving zeros and negative markers."""
    return np.sign(values) * np.log1p(np.abs(values))


def make_measurement_pipeline(
    *,
    clip_columns=NONNEGATIVE_MEASUREMENT_COLUMNS,
    spearman_threshold=0.9,
    apply_log=False,
    pca_n_components=0.99,
    pca_random_state=None,
) -> Pipeline:
    """Create an unfitted pipeline with configurable clipping, filtering, and PCA.

    A fractional `pca_n_components` sets the retained variance target. An
    integer sets the number of components directly. None skips PCA and
    preserves the retained feature names. Logging is off by default to
    reproduce Section 1. Tune log__func with None (identity) or signed_log.
    """
    steps = [
        ("clip_negative", ClipNegativeMeasurements(columns=clip_columns)),
        ("drop_all_zero", DropAllZeroColumns()),
        ("spearman", SpearmanFilter(threshold=spearman_threshold)),
        ("log", FunctionTransformer(signed_log if apply_log else None)),
        ("scale", StandardScaler().set_output(transform="pandas")),
    ]
    if pca_n_components is not None:
        pca = PCA(n_components=pca_n_components, random_state=pca_random_state)
        steps.extend(
            [
                ("pca", pca.set_output(transform="pandas")),
                ("name_components", FunctionTransformer(name_pca_components)),
            ]
        )
    return Pipeline(steps)


def _measurement_columns(X):
    return X.select_dtypes(include="number").columns.drop("Protocol").tolist()


def make_preprocessing_pipeline(**measurement_options) -> ColumnTransformer:
    """Accept numerical measurements plus raw Protocol, with metadata removed.

    Forward options to make_measurement_pipeline. Fixed protocol codes keep
    HOPOPT, TCP and UDP in the same order even when a fold lacks one of them.
    Other codes produce three zeros.
    """
    protocol = OneHotEncoder(
        categories=[[0, 6, 17]], handle_unknown="ignore", sparse_output=False
    )
    return ColumnTransformer(
        [
            (
                "measurements",
                make_measurement_pipeline(**measurement_options),
                _measurement_columns,
            ),
            ("protocol", protocol, ["Protocol"]),
        ]
    )
