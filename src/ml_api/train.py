"""Build, train and evaluate the house-price model.

Run ``python -m ml_api.train`` (with ``src`` on ``PYTHONPATH``) to train on
the real dataset, report any rows the API would refuse to score, print
cross-validation and test-set metrics next to a naive baseline, rank the
inputs by how much the model relies on them, and save the
fitted pipeline for the API to load, with its metadata next to it. A model
that does not clearly beat the baseline is not saved, and the command exits
with status 1.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, stdev

import pandas as pd
import sklearn
from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ml_api import __version__
from ml_api.data import (
    DEFAULT_RANDOM_STATE,
    FEATURE_COLUMNS,
    DatasetSplit,
    load_housing_data,
    train_test_data,
)
from ml_api.data_checks import format_data_check, rows_rejected_by_api
from ml_api.estimators import ClippedRegressor
from ml_api.features import add_ratio_features
from ml_api.model_store import (
    DEFAULT_MODEL_PATH,
    ModelMetadata,
    file_sha256,
    save_metadata,
    save_model,
)

#: Number of cross-validation folds: each one fits on 80% of the training rows.
CV_FOLDS: int = 5

#: Smallest cut in test RMSE, as a fraction of the baseline's, worth saving.
#: A floor that catches broken training runs, not a target for a good model.
MIN_IMPROVEMENT: float = 0.2

#: How many times each column is shuffled when measuring its importance. The
#: score is the average over the shuffles, so more repeats give a steadier
#: number at the cost of one extra ``predict`` call per column per repeat.
IMPORTANCE_REPEATS: int = 5


@dataclass(frozen=True)
class RegressionMetrics:
    """Test-set scores. MAE and RMSE are in target units ($100,000)."""

    mae: float
    rmse: float
    r2: float


@dataclass(frozen=True)
class CrossValidationResult:
    """RMSE of each cross-validation fold, in target units ($100,000)."""

    fold_rmses: tuple[float, ...]

    @property
    def rmse_mean(self) -> float:
        """Average RMSE over the folds."""
        return mean(self.fold_rmses)

    @property
    def rmse_std(self) -> float:
        """Sample standard deviation: how much the score depends on the split."""
        return stdev(self.fold_rmses)

    def summary(self) -> dict[str, float]:
        """Return the mean, spread and number of folds, as stored in metadata."""
        return {
            "rmse_mean": self.rmse_mean,
            "rmse_std": self.rmse_std,
            "n_folds": len(self.fold_rmses),
        }


@dataclass(frozen=True)
class TrainingResult:
    """A fitted pipeline with its test metrics and the baseline's metrics."""

    pipeline: Pipeline
    metrics: RegressionMetrics
    baseline_metrics: RegressionMetrics


def build_pipeline(random_state: int = DEFAULT_RANDOM_STATE) -> Pipeline:
    """Return an unfitted preprocessing + gradient-boosting pipeline.

    The booster is wrapped in :class:`~ml_api.estimators.ClippedRegressor`,
    so the saved model never predicts a value outside the training targets'
    range (no negative prices, nothing above the dataset's cap).
    """
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_ratio_features)),
            (
                "model",
                ClippedRegressor(
                    HistGradientBoostingRegressor(random_state=random_state)
                ),
            ),
        ]
    )


def evaluate(
    model: RegressorMixin | Pipeline, X: pd.DataFrame, y: pd.Series
) -> RegressionMetrics:
    """Score a fitted model's predictions for ``X`` against ``y``."""
    predictions = model.predict(X)
    return RegressionMetrics(
        mae=float(mean_absolute_error(y, predictions)),
        rmse=float(root_mean_squared_error(y, predictions)),
        r2=float(r2_score(y, predictions)),
    )


def cross_validate_rmse(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> CrossValidationResult:
    """Score the pipeline by k-fold cross-validation. Pass training data only.

    Folds are shuffled so the score does not depend on row order. The raw
    dataset is ordered by location, so unshuffled folds of it would each be a
    region missing from the training rows. ``train_test_data`` already
    shuffles, but this function should not rely on its caller for that.

    Like the random test split, shuffled folds measure error for new block
    groups in areas the model has seen, not for entirely unseen regions.
    """
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    # scikit-learn scores are "higher is better", so errors come back negated.
    scores = cross_val_score(
        build_pipeline(random_state),
        X,
        y,
        cv=folds,
        scoring="neg_root_mean_squared_error",
        error_score="raise",
    )
    return CrossValidationResult(tuple(float(-score) for score in scores))


@dataclass(frozen=True)
class FeatureImportance:
    """How much the test RMSE rises when one input column is shuffled.

    ``rmse_increase`` is in target units ($100,000). Around 0 means the model
    does not rely on the column; a negative value means shuffling it happened
    to help, which is noise around 0, not a sign that the column hurts.
    """

    feature: str
    rmse_increase: float


def feature_importances(
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = IMPORTANCE_REPEATS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> list[FeatureImportance]:
    """Rank the input columns by permutation importance, most important first.

    Each column of ``X`` is shuffled in turn, which breaks its link to the
    target while keeping its distribution, and the rise in RMSE is recorded.
    Pass the held-out test set: on training rows the score would also reward
    columns the model merely memorized.

    The columns are the pipeline's raw inputs, the ones the API accepts, so
    an engineered feature such as bedrooms per room counts towards the
    columns it is computed from. Correlated columns (``Latitude`` and
    ``Longitude``, ``AveRooms`` and ``AveBedrms``) partly stand in for each
    other, so shuffling one alone understates how much the pair matters.
    """
    result = permutation_importance(
        model,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats,
        random_state=random_state,
    )
    # The score is negated RMSE, so "original minus shuffled", which
    # scikit-learn reports, is exactly the rise in RMSE.
    importances = [
        FeatureImportance(feature=str(name), rmse_increase=float(value))
        for name, value in zip(X.columns, result.importances_mean, strict=True)
    ]
    return sorted(importances, key=lambda item: item.rmse_increase, reverse=True)


def feature_ranges(X: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Return the smallest and largest value of each column of ``X``.

    Pass the training rows: they are the values the model learned from. A
    tree ensemble only places splits between values it has seen, so it
    treats every value beyond the largest one alike, however far beyond it
    is: outside these ranges the model is extrapolating flatly. The
    result is keyed by column, in the order of ``X``, with plain floats so it
    can be written as JSON.
    """
    return {
        str(column): {"min": float(X[column].min()), "max": float(X[column].max())}
        for column in X.columns
    }


def train_and_evaluate(
    split: DatasetSplit, random_state: int = DEFAULT_RANDOM_STATE
) -> TrainingResult:
    """Fit the model and a mean-predicting baseline, then score both on the test set."""
    pipeline = build_pipeline(random_state).fit(split.X_train, split.y_train)
    baseline = DummyRegressor(strategy="mean").fit(split.X_train, split.y_train)
    return TrainingResult(
        pipeline=pipeline,
        metrics=evaluate(pipeline, split.X_test, split.y_test),
        baseline_metrics=evaluate(baseline, split.X_test, split.y_test),
    )


def rmse_improvement(
    metrics: RegressionMetrics, baseline_metrics: RegressionMetrics
) -> float:
    """Return the fraction of the baseline's RMSE that the model removes.

    1 is a perfect model, 0 is no better than the baseline, and a negative
    value is worse than it. A baseline that is already perfect (a constant
    target) leaves nothing to improve, so the result is 0.
    """
    if baseline_metrics.rmse == 0:
        return 0.0
    return 1 - metrics.rmse / baseline_metrics.rmse


def build_metadata(
    result: TrainingResult,
    cross_validation: CrossValidationResult,
    split: DatasetSplit,
    model_sha256: str,
    importances: Sequence[FeatureImportance] = (),
    trained_at: datetime | None = None,
) -> ModelMetadata:
    """Describe a training run: when, with what, on how much data, how well.

    ``trained_at`` defaults to now, in UTC, so timestamps from machines in
    different time zones compare correctly. ``importances`` are stored in the
    order given (most important first, as :func:`feature_importances`
    returns them); none means "not recorded". The input ranges always come
    from ``split.X_train``, the rows the model was fitted on, never the test
    set.
    """
    trained_at = trained_at or datetime.now(UTC)
    return ModelMetadata(
        trained_at=trained_at.isoformat(timespec="seconds"),
        package_version=__version__,
        sklearn_version=sklearn.__version__,
        feature_columns=list(FEATURE_COLUMNS),
        n_train_rows=len(split.X_train),
        n_test_rows=len(split.X_test),
        metrics=asdict(result.metrics),
        baseline_metrics=asdict(result.baseline_metrics),
        model_sha256=model_sha256,
        cross_validation=cross_validation.summary(),
        feature_importance=[asdict(item) for item in importances] or None,
        feature_ranges=feature_ranges(split.X_train),
    )


def format_metrics(name: str, metrics: RegressionMetrics) -> str:
    """Return one printable line of metrics."""
    return (
        f"{name:<10} MAE={metrics.mae:.3f}  RMSE={metrics.rmse:.3f}  "
        f"R2={metrics.r2:.3f}"
    )


def format_cross_validation(result: CrossValidationResult) -> str:
    """Return one printable line with the mean and spread of the fold scores."""
    return (
        f"{'model CV':<10} RMSE={result.rmse_mean:.3f} +/- {result.rmse_std:.3f} "
        f"({len(result.fold_rmses)} folds of the training set)"
    )


def format_importances(importances: Sequence[FeatureImportance]) -> str:
    """Return one line per input column, most important first."""
    lines = ["importance (test RMSE increase when the column is shuffled)"]
    lines += [f"  {item.feature:<10} {item.rmse_increase:+.3f}" for item in importances]
    return "\n".join(lines)


def improvement_fraction(text: str) -> float:
    """Parse a ``--min-improvement`` value: at least 0 and below 1."""
    value = float(text)  # argparse reports the ValueError as a usage error
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 0 and below 1, got {text}")
    return value


def main(argv: Sequence[str] | None = None) -> None:
    """Train on the real dataset, print the results, save the model and metadata.

    Exits with status 1, leaving any existing model in place, if the new one
    does not beat the baseline by at least ``--min-improvement``.
    """
    parser = argparse.ArgumentParser(description="Train the house-price model.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="where to save the model (default: %(default)s)",
    )
    parser.add_argument(
        "--min-improvement",
        type=improvement_fraction,
        default=MIN_IMPROVEMENT,
        help="save the model only if its test RMSE is at least this fraction "
        "below the baseline's (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    frame = load_housing_data()
    # Informational: a few odd census rows do not make the model unusable,
    # but they show whether the API's input rules match the real data.
    print(format_data_check(rows_rejected_by_api(frame), len(frame)))
    split = train_test_data(frame)
    cross_validation = cross_validate_rmse(split.X_train, split.y_train)
    result = train_and_evaluate(split)
    print(format_cross_validation(cross_validation))
    print(format_metrics("baseline", result.baseline_metrics))
    print(format_metrics("model", result.metrics))
    importances = feature_importances(result.pipeline, split.X_test, split.y_test)
    print(format_importances(importances))
    improvement = rmse_improvement(result.metrics, result.baseline_metrics)
    if improvement < args.min_improvement:
        sys.exit(
            f"Model not saved: it improves on the baseline's test RMSE by "
            f"{improvement:.1%}, but at least {args.min_improvement:.1%} is required."
        )
    save_model(result.pipeline, args.output)
    # Hash the file as written, so the metadata names exactly this artifact.
    metadata = build_metadata(
        result, cross_validation, split, file_sha256(args.output), importances
    )
    metadata_file = save_metadata(metadata, args.output)
    print(f"Saved model to {args.output} and its metadata to {metadata_file}")


if __name__ == "__main__":
    main()
