"""Keep the example requests in ``examples/requests`` truthful.

Docs examples rot quietly: a field gets renamed and the copy-paste example in
the README still "looks" right. Sending each file through the real app makes
that drift a test failure. The file name encodes the expected outcome:
``invalid_*.json`` must be rejected, everything else must be accepted.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml_api.api import create_app
from ml_api.data import train_test_data
from ml_api.model_store import save_model
from ml_api.schemas import HouseFeatures
from ml_api.train import build_pipeline

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "requests"
INVALID_PREFIX = "invalid_"


def example_files(*, valid: bool) -> list[Path]:
    """Return the example request files that should (or should not) validate."""
    return sorted(
        path
        for path in EXAMPLES_DIR.glob("*.json")
        if path.name.startswith(INVALID_PREFIX) != valid
    )


def load_example(path: Path) -> dict:
    """Read one example request body."""
    return json.loads(path.read_text(encoding="utf-8"))


VALID_EXAMPLES = example_files(valid=True)
INVALID_EXAMPLES = example_files(valid=False)


@pytest.fixture
def client(tmp_path, housing_frame):
    # Any trained model will do: these tests check the requests, not the
    # predictions, so a model fitted on the synthetic frame is enough.
    split = train_test_data(housing_frame)
    path = tmp_path / "model.joblib"
    save_model(build_pipeline().fit(split.X_train, split.y_train), path)
    with TestClient(create_app(path)) as test_client:
        yield test_client


def test_there_are_valid_and_invalid_examples():
    # Guards against a moved directory making the parametrized tests vanish.
    assert VALID_EXAMPLES
    assert INVALID_EXAMPLES


@pytest.mark.parametrize("path", VALID_EXAMPLES, ids=lambda p: p.name)
def test_valid_example_gets_a_prediction(client, path):
    response = client.post("/predict", json=load_example(path))

    assert response.status_code == 200, response.text
    # The value depends on the (synthetic) model; the shape must not.
    assert isinstance(response.json()["median_house_value"], float)


@pytest.mark.parametrize("path", INVALID_EXAMPLES, ids=lambda p: p.name)
def test_invalid_example_is_rejected(client, path):
    response = client.post("/predict", json=load_example(path))

    assert response.status_code == 422, response.text
    # FastAPI's validation errors say which field failed, so a client can
    # fix the request without guessing.
    assert response.json()["detail"], "422 should explain what was wrong"


def test_schema_example_matches_berkeley_file():
    # The /docs page and the examples folder should show the same request.
    schema_example = HouseFeatures.model_json_schema()["examples"][0]

    assert schema_example == load_example(EXAMPLES_DIR / "berkeley.json")
