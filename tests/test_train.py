import runpy
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import sklearn

from ml_api import __version__, data, train
from ml_api.data import FEATURE_COLUMNS, train_test_data
from ml_api.model_store import file_sha256, load_metadata, load_model
from ml_api.train import (
    build_metadata,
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


def test_main_prints_metrics_and_saves_model(
    monkeypatch, capsys, tmp_path, housing_frame
):
    monkeypatch.setattr(train, "load_housing_data", lambda: housing_frame)
    path = tmp_path / "model.joblib"

    train.main(["--output", str(path)])

    output = capsys.readouterr().out
    assert "baseline" in output
    assert "model" in output
    assert path.is_file()
    # load_metadata also checks that the metadata hashes to this model file.
    assert load_metadata(path).model_sha256 == file_sha256(path)


def test_build_metadata_describes_the_run(housing_frame):
    split = train_test_data(housing_frame)
    result = train_and_evaluate(split)
    trained_at = datetime(2026, 12, 16, 18, 49, tzinfo=timezone.utc)

    metadata = build_metadata(result, split, "abc123", trained_at=trained_at)

    assert metadata.trained_at == "2026-12-16T18:49:00+00:00"
    assert metadata.package_version == __version__
    assert metadata.sklearn_version == sklearn.__version__
    assert metadata.feature_columns == FEATURE_COLUMNS
    assert (metadata.n_train_rows, metadata.n_test_rows) == (80, 20)
    assert metadata.metrics == {
        "mae": result.metrics.mae,
        "rmse": result.metrics.rmse,
        "r2": result.metrics.r2,
    }
    assert metadata.baseline_metrics["rmse"] == result.baseline_metrics.rmse
    assert metadata.model_sha256 == "abc123"


def test_build_metadata_defaults_to_now_in_utc(housing_frame):
    split = train_test_data(housing_frame)

    metadata = build_metadata(train_and_evaluate(split), split, "abc123")

    assert datetime.fromisoformat(metadata.trained_at).utcoffset() == timedelta(0)


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_model_trained_as_script_loads_elsewhere(monkeypatch, tmp_path, housing_frame):
    """Run the module as ``python -m`` does, then load the file from this process.

    Fails if the pipeline refers to a function defined in the script itself.
    """
    path = tmp_path / "model.joblib"
    monkeypatch.setattr(data, "load_housing_data", lambda: housing_frame)
    monkeypatch.setattr(sys, "argv", ["train", "--output", str(path)])

    runpy.run_module("ml_api.train", run_name="__main__")

    prediction = load_model(path).predict(housing_frame[data.FEATURE_COLUMNS].head(1))
    assert prediction.shape == (1,)
