"""HTTP-level tests for the API, run in-process through FastAPI's TestClient.

They check what a client sees (status codes and response bodies), not the
functions behind the routes, so they would catch a mistake in the wiring
between validation, the model and the response.
"""

import json
from dataclasses import asdict, fields

import pytest
from fastapi.testclient import TestClient

import ml_api.api
from ml_api.api import (
    MODEL_PATH_ENV,
    TARGET_UNIT_USD,
    create_app,
    predict_value,
    predict_values,
)
from ml_api.data import FEATURE_COLUMNS, train_test_data
from ml_api.model_store import (
    ModelMetadata,
    file_sha256,
    metadata_path,
    save_metadata,
    save_model,
)
from ml_api.schemas import MAX_BATCH_SIZE, HouseFeatures, ModelInfoResponse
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
    # This client's model has no metadata, so the ranges are unknown (null).
    assert response.json() == {
        "median_house_value": pytest.approx(expected),
        "outside_training_range": None,
    }


def test_predict_value_converts_target_units_to_dollars():
    class FixedModel:
        def predict(self, X):
            assert list(X.columns) == FEATURE_COLUMNS  # training column order
            return [2.5]

    assert (
        predict_value(FixedModel(), HouseFeatures(**EXAMPLE)) == 2.5 * TARGET_UNIT_USD
    )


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


def test_model_trained_on_other_columns_gives_503_not_500s(tmp_path, housing_frame):
    # Without the check at load time, /health would say "ok" and then every
    # /predict call would fail with 500, because the columns do not match.
    split = train_test_data(housing_frame)
    renamed = split.X_train.rename(columns={"MedInc": "Income"})
    path = tmp_path / "model.joblib"
    save_model(build_pipeline().fit(renamed, split.y_train), path)

    with TestClient(create_app(path)) as test_client:
        health = test_client.get("/health")
        prediction = test_client.post("/predict", json=EXAMPLE)

    assert health.status_code == 503
    assert "missing ['MedInc']" in health.json()["detail"]
    assert prediction.status_code == 503


# --- Invalid requests: 422 that points at the problem -----------------------


@pytest.mark.parametrize(
    ("change", "bad_field"),
    [
        ({"MedInc": -1.0}, "MedInc"),  # impossible value
        ({"Latitude": 51.5}, "Latitude"),  # outside California
        ({"AveRooms": "many"}, "AveRooms"),  # not a number
        ({"MedIncome": 3.0}, "MedIncome"),  # typo: unknown field
        ({"AveBedrms": 50.0}, "AveBedrms"),  # more bedrooms than rooms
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


# --- Batch predictions ------------------------------------------------------

#: Two different rows, so a mix-up in the order of the results is visible.
SECOND_EXAMPLE = {**EXAMPLE, "MedInc": 1.5, "Latitude": 36.7, "Longitude": -119.8}


def test_batch_matches_single_predictions_in_request_order(client, pipeline):
    rows = [EXAMPLE, SECOND_EXAMPLE, EXAMPLE]

    response = client.post("/predict/batch", json={"instances": rows})

    assert response.status_code == 200
    expected = [predict_value(pipeline, HouseFeatures(**row)) for row in rows]
    assert response.json() == {
        "median_house_values": pytest.approx(expected),
        "outside_training_range": [None, None, None],
    }
    values = response.json()["median_house_values"]
    assert values[0] != values[1]  # otherwise the order check proves nothing


def test_predict_values_calls_the_model_once_for_all_rows():
    calls = []

    class RecordingModel:
        def predict(self, X):
            calls.append(len(X))
            return list(range(len(X)))

    rows = [HouseFeatures(**EXAMPLE)] * 3

    assert predict_values(RecordingModel(), rows) == [
        0,
        TARGET_UNIT_USD,
        2 * TARGET_UNIT_USD,
    ]
    assert calls == [3]


def test_batch_accepts_exactly_the_maximum_size(client):
    response = client.post(
        "/predict/batch", json={"instances": [EXAMPLE] * MAX_BATCH_SIZE}
    )

    assert response.status_code == 200
    assert len(response.json()["median_house_values"]) == MAX_BATCH_SIZE


@pytest.mark.parametrize(
    ("instances", "error_type"),
    [([], "too_short"), ([EXAMPLE] * (MAX_BATCH_SIZE + 1), "too_long")],
)
def test_batch_size_outside_limits_gives_422(client, instances, error_type):
    response = client.post("/predict/batch", json={"instances": instances})

    assert response.status_code == 422
    [error] = response.json()["detail"]
    assert error["type"] == error_type
    assert error["loc"] == ["body", "instances"]


def test_one_invalid_row_rejects_the_batch_and_names_the_row(client):
    rows = [EXAMPLE, {**EXAMPLE, "MedInc": -1.0}, EXAMPLE]

    response = client.post("/predict/batch", json={"instances": rows})

    assert response.status_code == 422
    locations = [error["loc"] for error in response.json()["detail"]]
    assert locations == [["body", "instances", 1, "MedInc"]]


@pytest.mark.parametrize(
    "body",
    [[EXAMPLE], {"rows": [EXAMPLE]}, {"instances": [EXAMPLE], "extra": 1}],
    ids=["bare-list", "wrong-key", "unknown-key"],
)
def test_batch_body_must_be_an_object_with_only_instances(client, body):
    assert client.post("/predict/batch", json=body).status_code == 422


def test_batch_503_without_model(client_without_model):
    response = client_without_model.post(
        "/predict/batch", json={"instances": [EXAMPLE]}
    )

    assert response.status_code == 503
    assert "missing.joblib" in response.json()["detail"]


# --- Model metadata ---------------------------------------------------------


def write_metadata(model_path, model_sha256=None):
    """Save metadata for the model at ``model_path`` and return it."""
    metadata = ModelMetadata(
        trained_at="2026-12-17T18:49:00+00:00",
        package_version="0.1.0",
        sklearn_version="1.9.1",
        feature_columns=list(FEATURE_COLUMNS),
        n_train_rows=80,
        n_test_rows=20,
        metrics={"mae": 0.3, "rmse": 0.45, "r2": 0.8},
        baseline_metrics={"mae": 0.9, "rmse": 1.1, "r2": 0.0},
        model_sha256=model_sha256 or file_sha256(model_path),
        cross_validation={"rmse_mean": 0.46, "rmse_std": 0.02, "n_folds": 5},
        feature_importance=[
            {"feature": "MedInc", "rmse_increase": 0.42},
            {"feature": "Latitude", "rmse_increase": 0.31},
        ],
        feature_ranges={
            column: {"min": 0.5, "max": 10.0} for column in FEATURE_COLUMNS
        },
    )
    save_metadata(metadata, model_path)
    return metadata


def test_model_info_serves_the_saved_metadata(model_path):
    metadata = write_metadata(model_path)

    with TestClient(create_app(model_path)) as test_client:
        response = test_client.get("/model")

    assert response.status_code == 200
    assert response.json() == asdict(metadata)


@pytest.mark.parametrize(
    "added_later", ["cross_validation", "feature_importance", "feature_ranges"]
)
def test_model_info_supports_metadata_saved_before_a_field_existed(
    model_path, added_later
):
    """An older model.json has no such key; it must not turn into a 404 or 500."""
    write_metadata(model_path)
    path = metadata_path(model_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved[added_later]
    path.write_text(json.dumps(saved), encoding="utf-8")

    with TestClient(create_app(model_path)) as test_client:
        response = test_client.get("/model")

    assert response.status_code == 200
    assert response.json() == {**saved, added_later: None}


def test_response_schema_has_exactly_the_metadata_fields():
    # If ModelMetadata gains a field, the API must expose it too (or this fails).
    assert set(ModelInfoResponse.model_fields) == {
        f.name for f in fields(ModelMetadata)
    }


def test_model_info_404_without_metadata_but_predictions_still_work(client):
    response = client.get("/model")

    assert response.status_code == 404
    assert "No metadata" in response.json()["detail"]
    # Metadata is informational: its absence must not take the service down.
    assert client.get("/health").status_code == 200
    assert client.post("/predict", json=EXAMPLE).status_code == 200


def test_model_info_404_when_metadata_describes_another_model(model_path):
    write_metadata(model_path, model_sha256="0" * 64)

    with TestClient(create_app(model_path)) as test_client:
        response = test_client.get("/model")

    assert response.status_code == 404
    assert "different model" in response.json()["detail"]


def test_model_info_503_without_model(client_without_model):
    response = client_without_model.get("/model")

    assert response.status_code == 503
    assert "missing.joblib" in response.json()["detail"]


# --- Inputs outside the training ranges -------------------------------------


#: A valid row with every input inside the ranges served by client_with_ranges.
IN_RANGE = {**EXAMPLE, "HouseAge": 5.0, "Population": 5.0}


@pytest.fixture
def client_with_ranges(model_path):
    """A client whose metadata says inputs were seen between 0.5 and 10.

    Latitude and Longitude get California-sized ranges instead, since the
    API would reject any location between 0.5 and 10.
    """
    write_metadata(model_path)
    path = metadata_path(model_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["feature_ranges"]["Latitude"] = {"min": 32.5, "max": 42.0}
    saved["feature_ranges"]["Longitude"] = {"min": -124.5, "max": -114.0}
    path.write_text(json.dumps(saved), encoding="utf-8")
    with TestClient(create_app(model_path)) as test_client:
        yield test_client


def test_predict_flags_nothing_for_a_row_inside_the_ranges(client_with_ranges):
    response = client_with_ranges.post("/predict", json=IN_RANGE)

    assert response.status_code == 200
    # Empty list, not null: the row was checked and nothing is outside.
    assert response.json()["outside_training_range"] == []


def test_predict_names_each_input_outside_the_ranges(client_with_ranges):
    row = {**IN_RANGE, "MedInc": 12.0, "Population": 0.0}

    response = client_with_ranges.post("/predict", json=row)

    # Still a 200 with a prediction: unusual is not invalid.
    assert response.status_code == 200
    assert isinstance(response.json()["median_house_value"], float)
    assert response.json()["outside_training_range"] == ["MedInc", "Population"]


def test_batch_flags_each_row_separately_in_request_order(client_with_ranges):
    rows = [IN_RANGE, {**IN_RANGE, "AveOccup": 50.0}, IN_RANGE]

    response = client_with_ranges.post("/predict/batch", json={"instances": rows})

    assert response.status_code == 200
    assert response.json()["outside_training_range"] == [[], ["AveOccup"], []]


def test_ranges_are_unknown_for_metadata_saved_before_they_existed(model_path):
    write_metadata(model_path)
    path = metadata_path(model_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["feature_ranges"]
    path.write_text(json.dumps(saved), encoding="utf-8")

    with TestClient(create_app(model_path)) as test_client:
        single = test_client.post("/predict", json=EXAMPLE)
        batch = test_client.post("/predict/batch", json={"instances": [EXAMPLE] * 2})

    assert single.json()["outside_training_range"] is None
    assert batch.json()["outside_training_range"] == [None, None]
