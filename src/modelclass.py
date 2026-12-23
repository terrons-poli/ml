from copy import deepcopy
import tempfile
import time
from typing import Self, TypedDict, Unpack, Literal

from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
    f1_score,
)
import sklearn.model_selection as sks
from sklearn.base import BaseEstimator, clone
from sklearn.pipeline import Pipeline
from numpy.typing import NDArray
import pandas as pd


class StratifiedTimeSeriesSplit(sks.BaseCrossValidator):
    def __init__(self, timestamps: pd.Series, n_splits: int=3):
        self.timestamps = pd.to_datetime(timestamps)
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y = None, groups = None):
        if y is None:
            raise ValueError("y is required for StratifiedTimeSeriesSplit")

        ts = self.timestamps.loc[X.index] if isinstance(X, pd.DataFrame) else self.timestamps
        helper = pd.DataFrame({
            "pos": np.arange(len(y)),
            "label": np.asarray(y),
            "Timestamp": np.asarray(ts),
        })

        tscv = sks.TimeSeriesSplit(n_splits=self.n_splits)
        folds_train = [[] for _ in range(self.n_splits)]
        folds_val = [[] for _ in range(self.n_splits)]

        for _, group in helper.groupby("label"):
            pos = group.sort_values("Timestamp", kind="mergesort")["pos"].to_numpy()
            for fold_idx, (tr,va) in enumerate(tscv.split(pos)):
                folds_train[fold_idx].append(pos[tr])
                folds_val[fold_idx].append(pos[va])

        for tr_parts, va_parts in zip(folds_train, folds_val):
            yield np.concatenate(tr_parts), np.concatenate(va_parts)

class _ModelClassOverrides(TypedDict, total=False):
    model: BaseEstimator
    X: pd.DataFrame | NDArray
    y: pd.DataFrame | NDArray
    fold: sks.BaseCrossValidator
    random_state: int | np.random.RandomState | None
    test_size: float | int | None


class ModelClass:
    def __init__(
        self,
        model: BaseEstimator,
        X: pd.DataFrame | NDArray,
        y: pd.DataFrame | NDArray,
        fold: sks.BaseCrossValidator,
        random_state: int | np.random.RandomState | None = 42,
        test_size: float | int | None = 0.2,
    ):
        self.model = model
        self.X = X
        self.y = y
        self.random_state = random_state
        self.fold = fold
        self.test_size = test_size
        self.X_train, self.X_test, self.y_train, self.y_test = sks.train_test_split(
            self.X,
            self.y,
            test_size=test_size,
            random_state=self.random_state,
            stratify=self.y,
        )
        self._init_tracking()

    def _init_tracking(self):
        self.default_model = None
        self.best_model = None
        self.param_distributions = None
        self.cv_results_ = None
        self.default_fit_time_ = None
        self.default_predict_time_ = None
        self.tuning_time_ = None
        self.best_fit_time_ = None
        self.best_predict_time_ = None

    @classmethod
    def with_stratified_fold(
        cls,
        model: BaseEstimator,
        X: pd.DataFrame | NDArray,
        y: pd.DataFrame | NDArray,
        k=3,
        random_state: int | np.random.RandomState | None = 42,
        test_size: float | int | None = 0.2,
    ):
        fold = sks.StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        return cls(model, X, y, fold, random_state, test_size)

    @classmethod
    def with_splits(
        cls,
        model: BaseEstimator,
        X_train: pd.DataFrame | NDArray,
        y_train: pd.DataFrame | NDArray,
        X_test: pd.DataFrame | NDArray,
        y_test: pd.DataFrame | NDArray,
        k=3,
        random_state: int | np.random.RandomState | None = 42,
        fold: sks.BaseCrossValidator | None = None
    ) -> Self:
        obj = cls.__new__(cls)
        obj.model = model
        obj.X_train = X_train
        obj.y_train = y_train
        obj.X_test = X_test
        obj.y_test = y_test
        # obj.X = pd.concat([X_train, X_test], axis=0)
        # obj.y = pd.concat([y_train, y_test], axis=0)
        obj.random_state = random_state
        obj.fold = (
            fold
            if fold is not None
            else sks.StratifiedKFold(n_splits=k, shuffle=True,random_state=random_state)
        )
        obj._init_tracking()

        return obj

    def copy_with(self, **changes: Unpack[_ModelClassOverrides]) -> Self:
        """Create a new experiment with the given constructor arguments replaced."""
        arguments: _ModelClassOverrides = {
            "model": self.model,
            "X": self.X,
            "y": self.y,
            "fold": self.fold,
            "random_state": deepcopy(self.random_state),
            "test_size": self.test_size,
        }
        arguments.update(changes)
        return type(self)(**arguments)

    def cross_validate(self):
        scores = sks.cross_val_score(
            self.model, self.X_train, self.y_train, cv=self.fold
        )
        return scores

    def fit_default(self):
        """Fit a fresh copy of the model with its default configuration and time it."""
        estimator = clone(self.model)
        t0 = time.perf_counter()
        estimator.fit(self.X_train, self.y_train)
        self.default_fit_time_ = time.perf_counter() - t0
        self.default_model = estimator
        return self.default_model

    def hyperparameter_tuning(
        self,
        param_distributions: map,
        scoring="accuracy",
        n_jobs=1,
        n_iter=10,
        verbose=0,
        *,
        method: Literal["random", "grid"] = "random",
    ):
        options = dict(scoring=scoring, cv=self.fold, n_jobs=n_jobs, verbose=verbose)

        with tempfile.TemporaryDirectory() as cache_dir:
            estimator = clone(self.model)
            if isinstance(estimator, Pipeline):
                estimator.set_params(memory=cache_dir)

            if method == "random":
                search = sks.RandomizedSearchCV(
                    estimator,
                    param_distributions,
                    random_state=self.random_state,
                    n_iter=n_iter,
                    **options,
                )
            elif method == "grid":
                search = sks.GridSearchCV(estimator, param_distributions, **options)
            else:
                raise ValueError(f"Unknown search method: {method!r}")

            t0 = time.perf_counter()
            search.fit(self.X_train, self.y_train)
            self.tuning_time_ = time.perf_counter() - t0
            self.best_fit_time_ = float(search.refit_time_)
            self.cv_results_ = search.cv_results_
            best_est = search.best_estimator_
            if isinstance(best_est, Pipeline):
                best_est.set_params(memory=None)
            self.best_model = best_est
            self.param_distributions = param_distributions

            return self.best_model, search.best_params_, search.best_score_

    def _get_estimator(self, use_default: bool = False):
        if use_default:
            if self.default_model is None:
                raise ValueError("Run fit_default() first.")
            return self.default_model
        if self.best_model is None:
            raise ValueError("Run hyperparameter_tuning() first.")
        return self.best_model

    def evaluate_model(self, split: Literal["train", "test"] = "test", use_default: bool = False):
        estimator = self._get_estimator(use_default=use_default)
        X_eval, y_eval = (
            (self.X_train, self.y_train) if split == "train" else (self.X_test, self.y_test)
        )
        t0 = time.perf_counter()
        y_pred = estimator.predict(X_eval)
        elapsed = time.perf_counter() - t0
        if split == "test":
            if use_default:
                self.default_predict_time_ = elapsed
            else:
                self.best_predict_time_ = elapsed
        return classification_report(y_eval, y_pred, zero_division=0)

    def evaluate_train_test(self, use_default: bool = False):
        """Evaluate on both training and test sets, printing metrics, overfit gap, and timing."""
        estimator = self._get_estimator(use_default=use_default)
        y_pred_train = estimator.predict(self.X_train)
        t0 = time.perf_counter()
        y_pred_test = estimator.predict(self.X_test)
        pred_time = time.perf_counter() - t0

        if use_default:
            self.default_predict_time_ = pred_time
            fit_time = self.default_fit_time_
            stage = "Default"
        else:
            self.best_predict_time_ = pred_time
            fit_time = self.best_fit_time_
            stage = "Tuned"

        train_acc = accuracy_score(self.y_train, y_pred_train)
        test_acc = accuracy_score(self.y_test, y_pred_test)
        train_f1 = f1_score(self.y_train, y_pred_train, average="macro", zero_division=0)
        test_f1 = f1_score(self.y_test, y_pred_test, average="macro", zero_division=0)
        gap = train_f1 - test_f1

        print(f"=== {stage} Model Summary ===")
        print(
            f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
            f"Train F1-macro: {train_f1:.4f} | Test F1-macro: {test_f1:.4f} | "
            f"Gap (Train - Test F1): {gap:+.4f}"
        )
        time_info = f"Fit time: {fit_time:.2f}s | Test predict time: {pred_time:.2f}s"
        if not use_default and self.tuning_time_ is not None:
            time_info += f" | Total CV tuning time: {self.tuning_time_:.2f}s"
        print(time_info)
        print("\n--- Training Set Classification Report ---")
        print(classification_report(self.y_train, y_pred_train, zero_division=0))
        print("--- Test Set Classification Report ---")
        print(classification_report(self.y_test, y_pred_test, zero_division=0))

        return {
            "train_acc": train_acc,
            "test_acc": test_acc,
            "train_f1_macro": train_f1,
            "test_f1_macro": test_f1,
            "overfit_gap": gap,
            "fit_time": fit_time,
            "predict_time": pred_time,
            "tuning_time": None if use_default else self.tuning_time_,
        }

    def get_summary(self, name: str, split_name: str, use_default: bool = False) -> dict:
        """Return a summary row for comparison tables (accuracy, F1, overfit gap, and time)."""
        estimator = self._get_estimator(use_default=use_default)
        y_pred_train = estimator.predict(self.X_train)
        t0 = time.perf_counter()
        y_pred_test = estimator.predict(self.X_test)
        pred_time = time.perf_counter() - t0

        if use_default:
            self.default_predict_time_ = pred_time
            fit_time = self.default_fit_time_
            tuning_time = 0.0
            stage = "Default"
        else:
            self.best_predict_time_ = pred_time
            fit_time = self.best_fit_time_
            tuning_time = self.tuning_time_
            stage = "Tuned"

        train_acc = accuracy_score(self.y_train, y_pred_train)
        test_acc = accuracy_score(self.y_test, y_pred_test)
        train_f1 = f1_score(self.y_train, y_pred_train, average="macro", zero_division=0)
        test_f1 = f1_score(self.y_test, y_pred_test, average="macro", zero_division=0)
        test_f1_w = f1_score(self.y_test, y_pred_test, average="weighted", zero_division=0)

        return {
            "Model": name,
            "Split": split_name,
            "Stage": stage,
            "Train Acc": round(train_acc, 4),
            "Test Acc": round(test_acc, 4),
            "Train F1-macro": round(train_f1, 4),
            "Test F1-macro": round(test_f1, 4),
            "Test F1-weighted": round(test_f1_w, 4),
            "Overfit Gap": round(train_f1 - test_f1, 4),
            "Fit Time (s)": round(fit_time, 2) if fit_time is not None else np.nan,
            "Predict Time (s)": round(pred_time, 2),
            "Tuning Time (s)": round(tuning_time, 2) if tuning_time is not None else np.nan,
        }

    def show_values(self):
        print("X_train shape:", self.X_train.shape)
        print("X_test shape:", self.X_test.shape)
        print("y_train shape:", self.y_train.shape)
        print("y_test shape:", self.y_test.shape)

    def show_validation_curves(self, scoring="f1_macro", n_jobs=1):
        if self.best_model is None or self.param_distributions is None:
            raise ValueError("Run hyperparameter_tuning() first.")

        numeric_params = {}
        for param, values in self.param_distributions.items():
            valid_values = [
                v
                for v in values
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if len(valid_values) >= 2:
                numeric_params[param] = sorted(valid_values)

        if not numeric_params:
            raise ValueError(
                "Plotting requires at least two values for a numeric hyperparameter."
            )

        num_params = len(numeric_params)
        rows = (num_params + 1) // 2
        cols = 2 if num_params > 1 else 1

        figure, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
        axes_flat = np.atleast_1d(axes).flatten()

        with tempfile.TemporaryDirectory() as cache_dir:
            estimator = clone(self.best_model)
            if isinstance(estimator, Pipeline):
                estimator.set_params(memory=cache_dir)

            for i, (param, valid_values) in enumerate(numeric_params.items()):
                sks.ValidationCurveDisplay.from_estimator(
                    estimator,
                    self.X_train,
                    self.y_train,
                    param_name=param,
                    param_range=valid_values,
                    scoring=scoring,
                    cv=self.fold,
                    n_jobs=n_jobs,
                    ax=axes_flat[i],
                )
                axes_flat[i].set_title(f"Validation Curve: {param}")
                axes_flat[i].grid(True, linestyle="--", alpha=0.5)

        for j in range(num_params, len(axes_flat)):
            axes_flat[j].set_visible(False)

        plt.tight_layout()
        plt.show()

    def confusion_matrix(self, use_default: bool = False, title: str | None = None):
        estimator = self._get_estimator(use_default=use_default)
        if title is None:
            title = "Confusion Matrix (Default)" if use_default else "Confusion Matrix (Tuned)"

        fig, ax = plt.subplots(figsize=(10, 8))
        ConfusionMatrixDisplay.from_estimator(
            estimator,
            self.X_test,
            self.y_test,
            ax=ax,
            xticks_rotation=45,
            values_format="d",
        )
        ax.set_title(title)
        plt.tight_layout()
        plt.show()
