"""Happy-path checks for the app wiring. Error cases follow in later tests."""

import pytest
from fastapi.testclient import TestClient

from ml_api.api import TARGET_UNIT_USD, create_app, predict_value
from ml_api.data import FEATURE_COLUMNS, train_test_data
from ml_api.model_store import save_model
from ml_api.schemas import HouseFeatures
from ml_api.train import build_pipeline

EXAMPLE = HouseFeatures.model_json_schema()["examples"][0]


@pytest.fixture
def pipeline(housing_frame):
    split = train_test_data(housing_frame)
    return build_pipeline().fit(split.X_train, split.y_train)


@pytest.fixture
def client(tmp_path, pipeline):
    path = tmp_path / "model.joblib"
    save_model(pipeline, path)
    # The context manager runs the app's startup, which loads the model.
    with TestClient(create_app(path)) as test_client:
        yield test_client


def test_health_ok_when_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_returns_dollar_value_from_model(client, pipeline):
    response = client.post("/predict", json=EXAMPLE)

    assert response.status_code == 200
    expected = predict_value(pipeline, HouseFeatures(**EXAMPLE))
    assert response.json() == {"median_house_value": pytest.approx(expected)}


def test_predict_value_converts_target_units_to_dollars():
    class FixedModel:
        def predict(self, X):
            assert list(X.columns) == FEATURE_COLUMNS  # training column order
            return [2.5]

    assert predict_value(FixedModel(), HouseFeatures(**EXAMPLE)) == 2.5 * TARGET_UNIT_USD
