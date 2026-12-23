"""Reusable preprocessing for flow measurements."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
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

HEADER_COLUMNS = [
    "Fwd Header Length",
    "Fwd Header Length.1",
    "Bwd Header Length",
    "min_seg_size_forward",
]
# These columns describe the testbed or are categories, not flow measurements.
NON_MEASUREMENTS = ["Source Port", "Destination Port", "Protocol", "Inbound"]
# Protocol numbers from the IANA registry.
# https://www.iana.org/assignments/protocol-numbers/protocol-numbers.xhtml
PROTOCOL_NAMES = {0: "HOPOPT", 6: "TCP", 17: "UDP"}


def select_measurements(flows):
    """Return the numeric flow measurements as recorded by CICFlowMeter."""
    return flows.select_dtypes("number").drop(columns=NON_MEASUREMENTS)


def prepare_features(flows):
    """Clean the header columns and add one-hot protocol indicators.

    Each row is handled on its own, so this is safe before a train/test split.
    """
    features = select_measurements(flows)
    # A negative byte count is an extraction error. Store 0 for "not measured".
    features[HEADER_COLUMNS] = features[HEADER_COLUMNS].clip(lower=0)
    protocol = flows["Protocol"].map(PROTOCOL_NAMES).fillna("Unknown")
    indicators = pd.get_dummies(protocol, prefix="Protocol", dtype=int)
    return pd.concat([features, indicators], axis=1)


def signed_log(values):
    """Compress long tails and keep the sign, so -1 markers stay negative."""
    return np.sign(values) * np.log1p(np.abs(values))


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


def make_preprocessing_pipeline(
    *,
    clip_columns=NONNEGATIVE_MEASUREMENT_COLUMNS,
    spearman_threshold=0.9,
    pca_n_components=0.99,
    pca_random_state=None,
) -> Pipeline:
    """Create an unfitted pipeline with configurable clipping, filtering, and PCA.

    A fractional `pca_n_components` sets the retained variance target. An
    integer sets the number of components directly.
    """
    return Pipeline(
        [
            ("clip_negative", ClipNegativeMeasurements(columns=clip_columns)),
            ("drop_all_zero", DropAllZeroColumns()),
            ("spearman", SpearmanFilter(threshold=spearman_threshold)),
            ("scale", StandardScaler().set_output(transform="pandas")),
            (
                "pca",
                PCA(
                    n_components=pca_n_components,
                    random_state=pca_random_state,
                ).set_output(transform="pandas"),
            ),
            ("name_components", FunctionTransformer(name_pca_components)),
        ]
    )


def make_preprocess(*, threshold=0.9, pca_n_components=None):
    """Create the unfitted log-scale pipeline, with PCA as an optional last step.

    Use it on the output of `prepare_features` and fit it on training rows only.
    `pca_n_components=None` keeps the original features.
    """
    steps = [
        ("drop_all_zero", DropAllZeroColumns()),
        ("spearman", SpearmanFilter(threshold=threshold)),
        ("log", FunctionTransformer(signed_log)),
        ("scale", StandardScaler().set_output(transform="pandas")),
    ]
    if pca_n_components is not None:
        pca = PCA(n_components=pca_n_components, svd_solver="full")
        steps += [
            ("pca", pca.set_output(transform="pandas")),
            ("name_components", FunctionTransformer(name_pca_components)),
        ]
    return Pipeline(steps)
