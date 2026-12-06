import numpy as np
import pandas as pd
import pytest

from ml_api import train
from ml_api.data import train_test_data
from ml_api.train import (
    add_ratio_features,
    build_pipeline,
    evaluate,
    train_and_evaluate,
)


class FixedPredictions:
    """Stand-in model that returns known predictions."""

    def __init__(self, values):
        self.values = values

    def predict(self, X):
        return np.array(self.values)


def test_add_ratio_features_computes_ratio_without_changing_input():
    X = pd.DataFrame({"AveRooms": [4.0, 5.0], "AveBedrms": [1.0, 2.0]})

    result = add_ratio_features(X)

    assert result["BedrmsPerRoom"].tolist() == [0.25, 0.4]
    assert "BedrmsPerRoom" not in X.columns


def test_zero_rooms_gives_nan_not_infinity():
    X = pd.DataFrame({"AveRooms": [0.0], "AveBedrms": [1.0]})

    assert add_ratio_features(X)["BedrmsPerRoom"].isna().all()


def test_evaluate_matches_hand_calculated_metrics():
    y = pd.Series([1.0, 2.0, 3.0])

    # Errors are 0, 0 and 2. Squared error 4, total variance around the mean 2.
    metrics = evaluate(FixedPredictions([1.0, 2.0, 5.0]), pd.DataFrame(index=y.index), y)

    assert metrics.mae == pytest.approx(2 / 3)
    assert metrics.rmse == pytest.approx((4 / 3) ** 0.5)
    assert metrics.r2 == pytest.approx(-1.0)


def test_trained_model_beats_baseline(housing_frame):
    result = train_and_evaluate(train_test_data(housing_frame))

    assert result.metrics.rmse < result.baseline_metrics.rmse
    assert result.metrics.r2 > 0.5


def test_training_is_reproducible(housing_frame):
    split = train_test_data(housing_frame)

    first = train_and_evaluate(split)
    second = train_and_evaluate(split)

    assert first.metrics == second.metrics


def test_pipeline_predicts_from_raw_features(housing_frame):
    """Callers pass the 8 raw columns; the pipeline adds its own features."""
    split = train_test_data(housing_frame)
    pipeline = build_pipeline().fit(split.X_train, split.y_train)
    row = split.X_test.head(1).assign(AveRooms=0.0)

    prediction = pipeline.predict(row)

    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_main_prints_model_and_baseline(monkeypatch, capsys, housing_frame):
    monkeypatch.setattr(train, "load_housing_data", lambda: housing_frame)

    train.main()

    output = capsys.readouterr().out
    assert "baseline" in output
    assert "model" in output
