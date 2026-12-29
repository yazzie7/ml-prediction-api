import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

from ml_api.data import TARGET_COLUMN
from ml_api.estimators import ClippedRegressor
from ml_api.model_store import load_model, save_model
from ml_api.train import build_pipeline


def linear_data() -> tuple[pd.DataFrame, pd.Series]:
    """y = x on x in [1, 3], so a linear fit extrapolates past both ends."""
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    return X, pd.Series([1.0, 2.0, 3.0])


def test_predictions_are_clipped_to_the_training_target_range():
    X, y = linear_data()
    model = ClippedRegressor(LinearRegression()).fit(X, y)

    predictions = model.predict(pd.DataFrame({"x": [-10.0, 2.5, 50.0]}))

    np.testing.assert_allclose(predictions, [1.0, 2.5, 3.0])


def test_predictions_inside_the_range_match_the_wrapped_model():
    X, y = linear_data()
    clipped = ClippedRegressor(LinearRegression()).fit(X, y)
    plain = LinearRegression().fit(X, y)

    inside = pd.DataFrame({"x": [1.0, 1.7, 2.9]})

    np.testing.assert_allclose(clipped.predict(inside), plain.predict(inside))


def test_fit_leaves_the_passed_estimator_unfitted():
    # It fits a clone, so the same unfitted estimator can be reused safely.
    inner = LinearRegression()
    ClippedRegressor(inner).fit(*linear_data())

    assert not hasattr(inner, "coef_")


def test_clone_keeps_parameters_and_drops_fitted_state():
    # cross_val_score clones the pipeline for each fold; this must work.
    model = ClippedRegressor(LinearRegression(fit_intercept=False)).fit(*linear_data())

    copy = clone(model)

    assert copy.get_params()["estimator__fit_intercept"] is False
    assert not hasattr(copy, "estimator_")


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        ClippedRegressor(LinearRegression()).predict(pd.DataFrame({"x": [1.0]}))


def test_fit_on_no_targets_raises():
    with pytest.raises(ValueError, match="at least one target"):
        ClippedRegressor(LinearRegression()).fit(
            pd.DataFrame({"x": []}), pd.Series([], dtype=float)
        )


def test_records_input_columns_for_the_api_column_check():
    X, y = linear_data()
    model = ClippedRegressor(LinearRegression()).fit(X, y)

    assert list(model.feature_names_in_) == ["x"]
    assert model.n_features_in_ == 1


def test_saved_pipeline_never_predicts_outside_the_target_range(
    housing_frame, tmp_path
):
    X = housing_frame.drop(columns=TARGET_COLUMN)
    y = housing_frame[TARGET_COLUMN]
    path = tmp_path / "model.joblib"
    save_model(build_pipeline().fit(X, y), path)
    model = load_model(path)

    # Far beyond the training inputs at both ends.
    extremes = pd.concat([X * 0.01, X * 100], ignore_index=True)
    extremes["Latitude"] = X["Latitude"].tolist() * 2
    extremes["Longitude"] = X["Longitude"].tolist() * 2
    predictions = model.predict(extremes)

    assert predictions.min() >= y.min()
    assert predictions.max() <= y.max()
