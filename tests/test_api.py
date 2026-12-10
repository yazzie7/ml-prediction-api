"""HTTP-level tests for the API, run in-process through FastAPI's TestClient.

They check what a client sees (status codes and response bodies), not the
functions behind the routes, so they would catch a mistake in the wiring
between validation, the model and the response.
"""

import pytest
from fastapi.testclient import TestClient

import ml_api.api
from ml_api.api import MODEL_PATH_ENV, TARGET_UNIT_USD, create_app, predict_value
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
def model_path(tmp_path, pipeline):
    path = tmp_path / "model.joblib"
    save_model(pipeline, path)
    return path


@pytest.fixture
def client(model_path):
    # The context manager runs the app's startup, which loads the model.
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(tmp_path):
    with TestClient(create_app(tmp_path / "missing.joblib")) as test_client:
        yield test_client


# --- Happy path -------------------------------------------------------------


def test_health_ok_when_model_loaded(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "detail": None}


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


def test_model_is_loaded_once_not_per_request(monkeypatch, model_path):
    calls = []
    real_load = ml_api.api.load_model

    def counting_load(path):
        calls.append(path)
        return real_load(path)

    monkeypatch.setattr(ml_api.api, "load_model", counting_load)
    with TestClient(create_app(model_path)) as test_client:
        for _ in range(3):
            assert test_client.post("/predict", json=EXAMPLE).status_code == 200

    assert calls == [model_path]


def test_model_path_read_from_environment(monkeypatch, model_path):
    monkeypatch.setenv(MODEL_PATH_ENV, str(model_path))

    with TestClient(create_app()) as test_client:
        assert test_client.get("/health").status_code == 200


# --- Model unavailable: 503 with the reason ---------------------------------


def test_health_503_explains_missing_model(client_without_model):
    response = client_without_model.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert "missing.joblib" in body["detail"]
    assert "python -m ml_api.train" in body["detail"]


def test_predict_503_without_model(client_without_model):
    response = client_without_model.post("/predict", json=EXAMPLE)

    assert response.status_code == 503
    assert "missing.joblib" in response.json()["detail"]


def test_corrupt_model_file_gives_503_not_a_crash(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"not a joblib file")

    with TestClient(create_app(path)) as test_client:
        response = test_client.get("/health")

    assert response.status_code == 503
    assert "Could not read" in response.json()["detail"]


# --- Invalid requests: 422 that points at the problem -----------------------


@pytest.mark.parametrize(
    ("change", "bad_field"),
    [
        ({"MedInc": -1.0}, "MedInc"),  # impossible value
        ({"Latitude": 51.5}, "Latitude"),  # outside California
        ({"AveRooms": "many"}, "AveRooms"),  # not a number
        ({"MedIncome": 3.0}, "MedIncome"),  # typo: unknown field
    ],
)
def test_invalid_field_gives_422_naming_it(client, change, bad_field):
    response = client.post("/predict", json={**EXAMPLE, **change})

    assert response.status_code == 422
    locations = [error["loc"] for error in response.json()["detail"]]
    assert ["body", bad_field] in locations


def test_every_missing_field_is_reported_at_once(client):
    response = client.post("/predict", json={})

    assert response.status_code == 422
    reported = {error["loc"][-1] for error in response.json()["detail"]}
    assert reported == set(FEATURE_COLUMNS)


def test_malformed_json_gives_422(client):
    response = client.post(
        "/predict",
        content=b'{"MedInc": 8.3,',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "json_invalid"


def test_wrong_method_gives_405(client):
    assert client.get("/predict").status_code == 405


def test_unknown_route_gives_404(client):
    assert client.get("/predictions").status_code == 404
