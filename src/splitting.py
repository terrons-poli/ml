"""Chronological splits within each traffic class."""

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator, TimeSeriesSplit


def _time_blocks(y, timestamps):
    """Yield groups of row positions, one group per distinct time within a class."""
    if not y.index.is_unique or y.isna().any():
        raise ValueError("Labels need unique row IDs and no missing values.")
    times = pd.to_datetime(timestamps.loc[y.index])
    if times.isna().any():
        raise ValueError("Missing timestamps cannot be ordered.")
    for label, positions in y.groupby(y, observed=True).indices.items():
        ordered = positions[np.argsort(times.to_numpy()[positions], kind="stable")]
        values = times.to_numpy()[ordered]
        boundaries = np.flatnonzero(values[1:] != values[:-1]) + 1
        yield label, np.split(ordered, boundaries)


def temporal_holdout(y, timestamps, test_size=0.2):
    """Return positional indices at the closest valid per-class row boundary."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between zero and one.")
    train, test = [], []
    for label, blocks in _time_blocks(y, timestamps):
        if len(blocks) < 2:
            raise ValueError(f"{label} needs at least two distinct timestamps.")
        counts = np.cumsum([len(block) for block in blocks])
        target = counts[-1] * (1 - test_size)
        cut = np.argmin(np.abs(counts[:-1] - target)) + 1
        train.extend(blocks[:cut])
        test.extend(blocks[cut:])
    return np.concatenate(train), np.concatenate(test)


class StratifiedTimeSeriesSplit(BaseCrossValidator):
    """Expand training windows per class, with no global time cutoff.

    Each fold includes every class. Unequal block sizes can change proportions.
    Timestamps are indexed by row ID, while split returns positions in X.
    """

    def __init__(self, timestamps, n_splits=5):
        self.timestamps = timestamps
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if y is None:
            raise ValueError("Class labels are required.")
        if isinstance(y, pd.Series) and not y.index.equals(X.index):
            raise ValueError("X and y must have matching row IDs in the same order.")
        labels = pd.Series(y, index=X.index)
        splitter = TimeSeriesSplit(n_splits=self.n_splits)
        folds = [([], []) for _ in range(self.n_splits)]
        for label, blocks in _time_blocks(labels, self.timestamps):
            if len(blocks) <= self.n_splits:
                raise ValueError(
                    f"{label} needs at least {self.n_splits + 1} distinct timestamps."
                )
            for (train, valid), (past, future) in zip(folds, splitter.split(blocks)):
                train.extend(blocks[i] for i in past)
                valid.extend(blocks[i] for i in future)
        for train, valid in folds:
            yield np.concatenate(train), np.concatenate(valid)
