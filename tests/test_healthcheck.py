"""Tests for the container health check, against a real local HTTP server.

A real server (rather than a mocked urlopen) checks the actual behaviour the
Docker HEALTHCHECK relies on: status codes, refused connections, timeouts.
"""

import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ml_api.healthcheck import is_healthy, main


class _Handler(BaseHTTPRequestHandler):
    """Answers each path with the status code it names, e.g. /status/503."""

    def do_GET(self) -> None:  # noqa: N802 (name required by the base class)
        if self.path == "/slow":
            time.sleep(1.0)
            code = 200
        else:
            code = int(self.path.rsplit("/", 1)[-1])
        self.send_response(code)
        self.end_headers()

    def log_message(self, *args: object) -> None:
        """Keep test output quiet."""


@pytest.fixture
def base_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def closed_port_url() -> str:
    # Bind to a free port, then release it: nothing is listening there.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    return f"http://127.0.0.1:{port}/health"


def test_healthy_on_200(base_url):
    assert is_healthy(f"{base_url}/status/200")


@pytest.mark.parametrize("code", [404, 500, 503])
def test_unhealthy_on_error_status(base_url, code):
    # 503 is what /health returns when the model failed to load.
    assert not is_healthy(f"{base_url}/status/{code}")


def test_unhealthy_when_nothing_is_listening(closed_port_url):
    assert not is_healthy(closed_port_url)


def test_unhealthy_on_timeout(base_url):
    assert not is_healthy(f"{base_url}/slow", timeout=0.1)


def test_main_exit_codes(base_url, closed_port_url):
    assert main([f"{base_url}/status/200"]) == 0
    assert main([f"{base_url}/status/503"]) == 1
    assert main([closed_port_url]) == 1
