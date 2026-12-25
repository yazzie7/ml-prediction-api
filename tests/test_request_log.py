"""Tests for request IDs, the access log and the logging config."""

import io
import json
import logging
import logging.config
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import ml_api
from ml_api.api import create_app
from ml_api.request_log import REQUEST_ID_HEADER, request_id_from
from ml_api.schemas import HouseFeatures

EXAMPLE = HouseFeatures.model_json_schema()["examples"][0]
LOG_CONFIG = Path(ml_api.__file__).parent / "log_config.json"


@pytest.fixture
def client(tmp_path):
    # No model is needed: /health answers 503, which is still a logged request.
    with TestClient(create_app(tmp_path / "missing.joblib")) as test_client:
        yield test_client


def access_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == "ml_api.access"]


@pytest.mark.parametrize("value", ["abc-123", "lb.trace_42", "a" * 128])
def test_safe_client_ids_are_kept(value):
    assert request_id_from(value) == value


@pytest.mark.parametrize(
    "value", [None, "", "has space", "line\nbreak", "a" * 129, "ünïcode"]
)
def test_missing_or_unsafe_ids_are_replaced(value):
    new_id = request_id_from(value)
    assert new_id != value
    assert len(new_id) == 32 and new_id.isalnum()


def test_generated_ids_differ_between_requests(client):
    first = client.get("/health").headers[REQUEST_ID_HEADER]
    second = client.get("/health").headers[REQUEST_ID_HEADER]
    assert first != second


def test_client_id_is_echoed_and_logged(client, caplog):
    caplog.set_level(logging.INFO, logger="ml_api.access")
    response = client.get("/health", headers={REQUEST_ID_HEADER: "trace-7"})
    assert response.headers[REQUEST_ID_HEADER] == "trace-7"
    [line] = access_lines(caplog)
    assert line.startswith("GET /health 503 ")
    assert line.endswith("ms request_id=trace-7")


def test_validation_errors_are_logged_with_their_status(client, caplog):
    caplog.set_level(logging.INFO, logger="ml_api.access")
    response = client.post("/predict", json={**EXAMPLE, "MedInc": -1})
    assert response.status_code == 422
    assert REQUEST_ID_HEADER in response.headers
    [line] = access_lines(caplog)
    assert line.startswith("POST /predict 422 ")


def test_unhandled_error_gives_500_with_id_and_traceback(client, caplog):
    caplog.set_level(logging.INFO, logger="ml_api.access")

    @client.app.get("/boom")
    def boom() -> None:
        raise RuntimeError("kaboom")

    response = client.get("/boom", headers={REQUEST_ID_HEADER: "trace-500"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}
    assert response.headers[REQUEST_ID_HEADER] == "trace-500"
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert "trace-500" in error.getMessage()
    assert error.exc_info[0] is RuntimeError
    assert access_lines(caplog)[-1].startswith("GET /boom 500 ")


def test_log_config_sends_app_logs_to_stdout_and_mutes_uvicorn_access(
    monkeypatch,
):
    """The JSON file uvicorn loads in Docker is valid and routes what we need."""
    config = json.loads(LOG_CONFIG.read_text())
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdout", stdout)
    loggers = ["ml_api", "uvicorn", "uvicorn.access"]
    # dictConfig changes these loggers process-wide; put them back afterwards
    # so the setting does not leak into other tests.
    saved = {
        name: (lg.handlers[:], lg.level, lg.propagate)
        for name, lg in ((n, logging.getLogger(n)) for n in loggers)
    }
    try:
        logging.config.dictConfig(config)
        logging.getLogger("ml_api.access").info("GET /health 200 1.0ms")
        logging.getLogger("uvicorn.access").info("duplicate access line")
    finally:
        for name, (handlers, level, propagate) in saved.items():
            logger = logging.getLogger(name)
            logger.handlers[:] = handlers
            logger.setLevel(level)
            logger.propagate = propagate
    output = stdout.getvalue()
    assert "INFO ml_api.access: GET /health 200 1.0ms" in output
    assert "duplicate access line" not in output
