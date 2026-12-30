import runpy
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from ml_api import __version__, data, train
from ml_api.data import FEATURE_COLUMNS, TARGET_COLUMN, DatasetSplit, train_test_data
from ml_api.model_store import file_sha256, load_metadata, load_model
from ml_api.train import (
    CrossValidationResult,
    FeatureImportance,
    RegressionMetrics,
    build_metadata,
    build_pipeline,
    cross_validate_rmse,
    evaluate,
    feature_importances,
    feature_ranges,
    format_cross_validation,
    format_importances,
    rmse_improvement,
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
    metrics = evaluate(
        FixedPredictions([1.0, 2.0, 5.0]), pd.DataFrame(index=y.index), y
    )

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


def test_cross_validation_summarizes_fold_scores():
    result = CrossValidationResult(fold_rmses=(1.0, 2.0, 3.0))

    assert result.rmse_mean == pytest.approx(2.0)
    assert result.rmse_std == pytest.approx(1.0)
    assert "RMSE=2.000 +/- 1.000 (3 folds" in format_cross_validation(result)
    assert result.summary() == {"rmse_mean": 2.0, "rmse_std": 1.0, "n_folds": 3}


def test_cross_validation_scores_every_fold_reproducibly(housing_frame):
    X, y = data.split_features_target(housing_frame)

    first = cross_validate_rmse(X, y, n_splits=4)
    second = cross_validate_rmse(X, y, n_splits=4)

    assert len(first.fold_rmses) == 4
    # Positive errors (scikit-learn's are negated), better than guessing the mean.
    assert all(0 < rmse < y.std() for rmse in first.fold_rmses)
    assert first == second


def test_cross_validation_shuffles_ordered_rows(housing_frame):
    """Sorted rows make unshuffled folds score the model on unseen ranges."""
    X, y = data.split_features_target(housing_frame.sort_values("MedInc"))
    unshuffled = -cross_val_score(
        build_pipeline(), X, y, cv=5, scoring="neg_root_mean_squared_error"
    )

    assert cross_validate_rmse(X, y).rmse_mean < unshuffled.mean()


def test_main_cross_validates_on_training_rows_only(
    monkeypatch, tmp_path, housing_frame
):
    seen = []

    def fake_cross_validate(X, y):
        seen.append((X, y))
        return CrossValidationResult(fold_rmses=(1.0, 2.0))

    monkeypatch.setattr(train, "load_housing_data", lambda: housing_frame)
    monkeypatch.setattr(train, "cross_validate_rmse", fake_cross_validate)

    path = tmp_path / "model.joblib"
    train.main(["--output", str(path)])

    # The score that was computed is the one saved, not a recomputed one.
    saved = load_metadata(path).cross_validation
    assert saved == CrossValidationResult(fold_rmses=(1.0, 2.0)).summary()
    split = train_test_data(housing_frame)
    [(X, y)] = seen
    pd.testing.assert_frame_equal(X, split.X_train)
    pd.testing.assert_series_equal(y, split.y_train)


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
    rows = len(housing_frame)
    assert f"data check 0 of {rows} rows would be rejected by the API" in output
    assert "model CV" in output
    assert "baseline" in output
    assert "\nmodel  " in output
    assert "importance (test RMSE increase" in output
    assert path.is_file()
    # load_metadata also checks that the metadata hashes to this model file.
    assert load_metadata(path).model_sha256 == file_sha256(path)


@pytest.mark.parametrize(
    ("model_rmse", "baseline_rmse", "expected"),
    [
        (0.5, 2.0, 0.75),
        (2.0, 2.0, 0.0),
        (3.0, 2.0, -0.5),  # worse than the baseline
        (0.0, 0.0, 0.0),  # constant target: nothing to improve
    ],
)
def test_rmse_improvement_is_relative_to_the_baseline(
    model_rmse, baseline_rmse, expected
):
    def metrics(rmse):
        return RegressionMetrics(mae=0.0, rmse=rmse, r2=0.0)

    assert rmse_improvement(metrics(model_rmse), metrics(baseline_rmse)) == (
        pytest.approx(expected)
    )


def test_main_keeps_the_old_model_when_the_new_one_learned_nothing(
    monkeypatch, capsys, tmp_path, housing_frame
):
    """Shuffled targets have no link to the features, so nothing can be learned."""
    target = housing_frame[TARGET_COLUMN]
    shuffled = np.random.default_rng(0).permutation(target)
    broken_frame = housing_frame.assign(**{TARGET_COLUMN: shuffled})
    monkeypatch.setattr(train, "load_housing_data", lambda: broken_frame)
    path = tmp_path / "model.joblib"
    path.write_bytes(b"previous model")

    with pytest.raises(SystemExit) as exit_info:
        train.main(["--output", str(path)])

    # sys.exit with a message prints it to stderr and exits with status 1.
    assert "Model not saved" in str(exit_info.value)
    assert "baseline" in capsys.readouterr().out  # the scores explain why
    assert path.read_bytes() == b"previous model"
    assert list(tmp_path.iterdir()) == [path]  # no metadata either


def test_min_improvement_option_sets_the_limit(monkeypatch, tmp_path, housing_frame):
    monkeypatch.setattr(train, "load_housing_data", lambda: housing_frame)
    path = tmp_path / "model.joblib"

    # The fixture's model passes the default limit, but is not 99% better.
    with pytest.raises(SystemExit, match="at least 99.0% is required"):
        train.main(["--output", str(path), "--min-improvement", "0.99"])

    assert not path.exists()


@pytest.mark.parametrize("value", ["-0.1", "1", "nan", "lots"])
def test_min_improvement_rejects_impossible_limits(capsys, value):
    with pytest.raises(SystemExit) as exit_info:
        train.main([f"--min-improvement={value}"])

    assert exit_info.value.code == 2  # argparse's usage-error status
    assert "--min-improvement" in capsys.readouterr().err


def test_build_metadata_describes_the_run(housing_frame):
    split = train_test_data(housing_frame)
    result = train_and_evaluate(split)
    cross_validation = CrossValidationResult(fold_rmses=(1.0, 2.0, 3.0))
    trained_at = datetime(2026, 12, 16, 18, 49, tzinfo=UTC)

    metadata = build_metadata(
        result, cross_validation, split, "abc123", trained_at=trained_at
    )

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
    assert metadata.cross_validation == cross_validation.summary()
    assert metadata.feature_importance is None  # none passed: not recorded


def test_build_metadata_defaults_to_now_in_utc(housing_frame):
    split = train_test_data(housing_frame)

    metadata = build_metadata(
        train_and_evaluate(split),
        CrossValidationResult(fold_rmses=(1.0, 2.0)),
        split,
        "abc123",
    )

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


def test_main_reports_rows_the_api_would_reject_but_still_trains(
    monkeypatch, capsys, tmp_path, housing_frame
):
    frame = housing_frame.copy()
    frame.loc[frame.index[7], "Longitude"] = -100.0
    monkeypatch.setattr(train, "load_housing_data", lambda: frame)
    path = tmp_path / "model.joblib"

    train.main(["--output", str(path)])

    output = capsys.readouterr().out
    assert f"data check 1 of {len(frame)} rows would be rejected" in output
    assert f"  row {frame.index[7]}: Longitude: " in output
    # A report, not a gate: odd census rows alone do not block a model.
    assert path.is_file()


# --- Feature importance -----------------------------------------------------


def test_feature_importances_rank_the_column_that_drives_the_target_first(
    housing_frame,
):
    # The fixture's target is 0.4 * MedInc plus noise.
    split = train_test_data(housing_frame)
    pipeline = build_pipeline().fit(split.X_train, split.y_train)

    importances = feature_importances(pipeline, split.X_test, split.y_test)

    assert [item.feature for item in importances][0] == "MedInc"
    assert sorted(item.feature for item in importances) == sorted(FEATURE_COLUMNS)
    increases = [item.rmse_increase for item in importances]
    assert increases == sorted(increases, reverse=True)
    assert increases[0] > 10 * max(abs(value) for value in increases[1:])


def test_columns_the_model_never_reads_score_exactly_zero(housing_frame):
    split = train_test_data(housing_frame)
    reads_only_income = make_pipeline(
        ColumnTransformer([("income", "passthrough", ["MedInc"])]),
        LinearRegression(),
    ).fit(split.X_train, split.y_train)

    importances = feature_importances(reads_only_income, split.X_test, split.y_test)

    by_feature = {item.feature: item.rmse_increase for item in importances}
    assert by_feature.pop("MedInc") > 0
    assert set(by_feature.values()) == {0.0}


def test_feature_importances_are_reproducible(housing_frame):
    split = train_test_data(housing_frame)
    pipeline = build_pipeline().fit(split.X_train, split.y_train)

    first = feature_importances(pipeline, split.X_test, split.y_test)
    second = feature_importances(pipeline, split.X_test, split.y_test)

    assert first == second


def test_format_importances_prints_one_signed_line_per_column():
    text = format_importances(
        [FeatureImportance("MedInc", 0.5), FeatureImportance("HouseAge", -0.0012)]
    )

    assert text.splitlines()[1:] == ["  MedInc     +0.500", "  HouseAge   -0.001"]


def test_build_metadata_keeps_the_importance_ranking(housing_frame):
    split = train_test_data(housing_frame)
    importances = [FeatureImportance("MedInc", 0.5), FeatureImportance("AveRooms", 0.1)]

    metadata = build_metadata(
        train_and_evaluate(split),
        CrossValidationResult(fold_rmses=(1.0, 2.0)),
        split,
        "abc123",
        importances,
    )

    assert metadata.feature_importance == [
        {"feature": "MedInc", "rmse_increase": 0.5},
        {"feature": "AveRooms", "rmse_increase": 0.1},
    ]


def test_main_saves_importances_from_the_test_rows(
    monkeypatch, tmp_path, housing_frame
):
    seen = []

    def fake_importances(model, X, y):
        seen.append(X)
        return [FeatureImportance("Latitude", 0.2), FeatureImportance("MedInc", 0.1)]

    monkeypatch.setattr(train, "load_housing_data", lambda: housing_frame)
    monkeypatch.setattr(train, "feature_importances", fake_importances)

    path = tmp_path / "model.joblib"
    train.main(["--output", str(path)])

    # Ranking order survives the JSON round trip (sort_keys sorts keys only).
    saved = load_metadata(path).feature_importance
    assert [item["feature"] for item in saved] == ["Latitude", "MedInc"]
    [X] = seen
    pd.testing.assert_frame_equal(X, train_test_data(housing_frame).X_test)


# --- Input ranges -----------------------------------------------------------


def test_feature_ranges_give_each_columns_min_and_max_in_order():
    X = pd.DataFrame({"MedInc": [3.0, 1.5, 8.0], "HouseAge": [10, 52, 1]})

    ranges = feature_ranges(X)

    assert ranges == {
        "MedInc": {"min": 1.5, "max": 8.0},
        "HouseAge": {"min": 1.0, "max": 52.0},
    }
    assert list(ranges) == ["MedInc", "HouseAge"]
    # Plain floats, not numpy scalars, so the metadata can be written as JSON.
    assert all(type(v) is float for r in ranges.values() for v in r.values())


def test_build_metadata_takes_ranges_from_the_training_rows_only(housing_frame):
    split = train_test_data(housing_frame)
    # Give the test rows a value far outside the training rows. Ranges drawn
    # from the test set (or the whole frame) would pick it up.
    X_test = split.X_test.copy()
    X_test.iloc[0, X_test.columns.get_loc("MedInc")] = 1000.0
    split = DatasetSplit(split.X_train, X_test, split.y_train, split.y_test)

    metadata = build_metadata(
        train_and_evaluate(split),
        CrossValidationResult(fold_rmses=(1.0, 2.0)),
        split,
        "abc123",
    )

    assert metadata.feature_ranges == feature_ranges(split.X_train)
    assert list(metadata.feature_ranges) == FEATURE_COLUMNS
    assert metadata.feature_ranges["MedInc"]["max"] < 1000.0


def test_main_saves_the_input_ranges(monkeypatch, tmp_path, housing_frame):
    monkeypatch.setattr(train, "load_housing_data", lambda: housing_frame)
    path = tmp_path / "model.joblib"

    train.main(["--output", str(path)])

    saved = load_metadata(path).feature_ranges
    expected = feature_ranges(train_test_data(housing_frame).X_train)
    assert saved == expected
