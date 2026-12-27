"""Tests for ``scripts/smoke.py``, run against a real uvicorn server.

The script exists to check a server over real HTTP, so these tests start
one on a free local port instead of using TestClient: that also covers the
parts TestClient skips, such as the socket and uvicorn itself.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from smoke import (
    CheckResult,
    check_batch,
    example_files,
    main,
    run_checks,
    send,
    wait_until_ready,
)

from ml_api.api import create_app
from ml_api.data import train_test_data
from ml_api.model_store import save_model
from ml_api.train import build_pipeline
from tests.test_api import write_metadata
from tests.test_examples import EXAMPLES_DIR


def _serve(app) -> Iterator[str]:
    """Run ``app`` with uvicorn in a thread; yield its base URL."""
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def model_path(tmp_path, housing_frame) -> Path:
    split = train_test_data(housing_frame)
    path = tmp_path / "model.joblib"
    save_model(build_pipeline().fit(split.X_train, split.y_train), path)
    write_metadata(path)
    return path


@pytest.fixture
def base_url(model_path) -> Iterator[str]:
    yield from _serve(create_app(model_path))


@pytest.fixture
def base_url_without_model(tmp_path) -> Iterator[str]:
    yield from _serve(create_app(tmp_path / "missing.joblib"))


@pytest.fixture
def closed_port_url() -> str:
    # Bind to a free port, then release it: nothing is listening there.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}"


# --- Against a working server -----------------------------------------------


def test_every_check_passes_against_a_working_server(base_url):
    results = run_checks(base_url, EXAMPLES_DIR)

    assert [r for r in results if not r.passed] == []
    # One check per example file, plus health, model, request ID and batch.
    assert len(results) == len(list(EXAMPLES_DIR.glob("*.json"))) + 4


def test_main_exits_0_and_reports_each_check(base_url, capsys):
    assert main([base_url, "--wait", "5"]) == 0

    output = capsys.readouterr().out
    assert "FAIL" not in output
    assert "POST /predict berkeley.json" in output
    assert output.strip().endswith("0 failed")


def test_send_returns_error_statuses_instead_of_raising(base_url):
    response = send("POST", f"{base_url}/predict", {"MedInc": "lots"})

    assert response.status == 422
    assert response.body["detail"]


# --- Against a broken server ------------------------------------------------


def test_main_exits_1_when_the_model_is_not_loaded(base_url_without_model, capsys):
    # /health answers 503, so the server never becomes ready.
    assert main([base_url_without_model, "--wait", "0"]) == 1

    assert "did not answer 200" in capsys.readouterr().out


def test_checks_fail_without_model_metadata(tmp_path, model_path):
    model_path.with_suffix(".json").unlink()
    for url in _serve(create_app(model_path)):
        results = {r.name: r for r in run_checks(url, EXAMPLES_DIR)}

    assert not results["GET /model"].passed
    assert results["GET /health"].passed


def test_missing_examples_directory_is_a_failure(base_url, tmp_path):
    results = run_checks(base_url, tmp_path / "nowhere")

    assert results == [
        CheckResult("example files found", False, str(tmp_path / "nowhere"))
    ]


def test_batch_check_fails_when_values_differ_from_single_calls(base_url):
    valid, _ = example_files(EXAMPLES_DIR)

    result = check_batch(base_url, valid, [123.0] * len(valid))

    assert not result.passed


# --- Waiting for the server -------------------------------------------------


def test_wait_returns_true_once_healthy(base_url):
    assert wait_until_ready(base_url, timeout=5)


def test_wait_gives_up_after_the_timeout(closed_port_url):
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    ready = wait_until_ready(
        closed_port_url, timeout=3, interval=1, clock=lambda: now[0], sleep=sleep
    )

    assert not ready
    # Tries at t=0, 1, 2 and 3, sleeping between attempts: refused
    # connections are retried, not reported as a failure straight away.
    assert sleeps == [1, 1, 1]
