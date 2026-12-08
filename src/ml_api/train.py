"""Build, train and evaluate the house-price model.

Run ``python -m ml_api.train`` (with ``src`` on ``PYTHONPATH``) to train on
the real dataset, print test-set metrics next to a naive baseline and save the
fitted pipeline for the API to load.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from ml_api.data import (
    DEFAULT_RANDOM_STATE,
    DatasetSplit,
    load_housing_data,
    train_test_data,
)
from ml_api.features import add_ratio_features
from ml_api.model_store import DEFAULT_MODEL_PATH, save_model


@dataclass(frozen=True)
class RegressionMetrics:
    """Test-set scores. MAE and RMSE are in target units ($100,000)."""

    mae: float
    rmse: float
    r2: float


@dataclass(frozen=True)
class TrainingResult:
    """A fitted pipeline with its test metrics and the baseline's metrics."""

    pipeline: Pipeline
    metrics: RegressionMetrics
    baseline_metrics: RegressionMetrics


def build_pipeline(random_state: int = DEFAULT_RANDOM_STATE) -> Pipeline:
    """Return an unfitted preprocessing + gradient-boosting pipeline."""
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(add_ratio_features)),
            ("model", HistGradientBoostingRegressor(random_state=random_state)),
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


def format_metrics(name: str, metrics: RegressionMetrics) -> str:
    """Return one printable line of metrics."""
    return (
        f"{name:<10} MAE={metrics.mae:.3f}  RMSE={metrics.rmse:.3f}  "
        f"R2={metrics.r2:.3f}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Train on the real dataset, print the results and save the model."""
    parser = argparse.ArgumentParser(description="Train the house-price model.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="where to save the model (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    result = train_and_evaluate(train_test_data(load_housing_data()))
    print(format_metrics("baseline", result.baseline_metrics))
    print(format_metrics("model", result.metrics))
    save_model(result.pipeline, args.output)
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
