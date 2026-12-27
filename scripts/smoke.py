"""Smoke-test a running API over real HTTP.

The unit tests call the app in-process with FastAPI's TestClient, so they
never see the Docker image: a broken ``CMD``, a missing file in the image or
a model that fails to load inside the container would all pass them. This
script talks to a server the way a client does, so CI can run it against the
container it just built::

    python scripts/smoke.py http://127.0.0.1:8000 --wait 120

It waits until ``/health`` answers 200, then checks every endpoint once and
sends each request in ``examples/requests`` (``invalid_*.json`` must get a
422, the others a prediction). It prints one line per check and exits 1 if
any failed. Only the standard library is used, so it runs on a CI runner or
a laptop with nothing installed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

#: Default location of the example request bodies, relative to the repo root.
DEFAULT_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "requests"

#: Example files with this prefix must be rejected with 422.
INVALID_PREFIX = "invalid_"

#: Seconds to wait for a single HTTP answer.
REQUEST_TIMEOUT = 10.0


@dataclass(frozen=True)
class HttpResponse:
    """The parts of an HTTP response the checks look at."""

    status: int
    headers: dict[str, str]
    body: object  # Parsed JSON, or None if the body was not JSON.


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one named check."""

    name: str
    passed: bool
    detail: str = ""


def send(
    method: str, url: str, payload: object = None, timeout: float = REQUEST_TIMEOUT
) -> HttpResponse:
    """Send one request and return the response, including 4xx/5xx ones.

    ``urlopen`` raises on error statuses; here they are ordinary results,
    because "this request must be rejected" is one of the things checked.
    Connection failures still raise ``OSError``.
    """
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return _to_response(response.status, response.headers, response.read())
    except urllib.error.HTTPError as error:
        return _to_response(error.code, error.headers, error.read())


def _to_response(status: int, headers, raw: bytes) -> HttpResponse:
    try:
        body = json.loads(raw) if raw else None
    except ValueError:
        body = None
    # Lower-case keys: header names are case-insensitive.
    return HttpResponse(status, {k.lower(): v for k, v in headers.items()}, body)


def wait_until_ready(
    base_url: str,
    timeout: float,
    interval: float = 1.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Poll ``/health`` until it answers 200; False if ``timeout`` runs out.

    A container needs a few seconds to start and load the model, and until
    then connections are refused, so failures here are retried rather than
    reported. At least one attempt is always made.
    """
    deadline = clock() + timeout
    while True:
        try:
            if send("GET", f"{base_url}/health", timeout=interval * 5).status == 200:
                return True
        except OSError:
            pass  # Not listening yet.
        if clock() >= deadline:
            return False
        sleep(interval)


def example_files(examples_dir: Path) -> tuple[list[Path], list[Path]]:
    """Return the (valid, invalid) example request files, sorted by name."""
    files = sorted(examples_dir.glob("*.json"))
    valid = [p for p in files if not p.name.startswith(INVALID_PREFIX)]
    invalid = [p for p in files if p.name.startswith(INVALID_PREFIX)]
    return valid, invalid


def _is_finite_number(value: object) -> bool:
    # bool is a subclass of int, but True is not a house price.
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def check_health(base_url: str) -> CheckResult:
    """``GET /health`` answers 200 with status "ok"."""
    response = send("GET", f"{base_url}/health")
    body = response.body if isinstance(response.body, dict) else {}
    ok = response.status == 200 and body.get("status") == "ok"
    return CheckResult("GET /health", ok, f"{response.status} {response.body}")


def check_model_info(base_url: str) -> CheckResult:
    """``GET /model`` answers 200 and names the model file by its hash."""
    response = send("GET", f"{base_url}/model")
    body = response.body if isinstance(response.body, dict) else {}
    sha = body.get("model_sha256")
    ok = response.status == 200 and isinstance(sha, str) and len(sha) == 64
    return CheckResult("GET /model", ok, f"{response.status} model_sha256={sha}")


def check_request_id(base_url: str) -> CheckResult:
    """A request ID sent by the client comes back in ``X-Request-ID``."""
    request = urllib.request.Request(f"{base_url}/health")
    request.add_header("X-Request-ID", "smoke-test-1")
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
        echoed = response.headers.get("X-Request-ID")
    return CheckResult("X-Request-ID echoed", echoed == "smoke-test-1", str(echoed))


def check_valid_example(base_url: str, path: Path) -> tuple[CheckResult, object]:
    """``POST /predict`` with ``path`` answers 200 with a finite number.

    Also returns the predicted value, so the batch check can compare to it.
    """
    response = send("POST", f"{base_url}/predict", _load(path))
    body = response.body if isinstance(response.body, dict) else {}
    value = body.get("median_house_value")
    ok = response.status == 200 and _is_finite_number(value)
    result = CheckResult(f"POST /predict {path.name}", ok, f"{response.status} {value}")
    return result, value


def check_invalid_example(base_url: str, path: Path) -> CheckResult:
    """``POST /predict`` with ``path`` is rejected with 422."""
    response = send("POST", f"{base_url}/predict", _load(path))
    return CheckResult(
        f"POST /predict {path.name} rejected",
        response.status == 422,
        str(response.status),
    )


def check_batch(
    base_url: str, paths: Sequence[Path], singles: Sequence[object]
) -> CheckResult:
    """``POST /predict/batch`` returns the same values as one-by-one calls.

    Both endpoints share one prediction function, so a difference would mean
    rows were reordered or mixed up on the way to the model.
    """
    payload = {"instances": [_load(path) for path in paths]}
    response = send("POST", f"{base_url}/predict/batch", payload)
    body = response.body if isinstance(response.body, dict) else {}
    values = body.get("median_house_values")
    ok = (
        response.status == 200
        and isinstance(values, list)
        and len(values) == len(singles)
        and all(
            _is_finite_number(b) and _is_finite_number(s) and math.isclose(b, s)
            for b, s in zip(values, singles, strict=True)
        )
    )
    return CheckResult(
        f"POST /predict/batch ({len(paths)} rows)", ok, f"{response.status} {values}"
    )


def run_checks(base_url: str, examples_dir: Path) -> list[CheckResult]:
    """Run every check against ``base_url`` and return the results in order."""
    valid, invalid = example_files(examples_dir)
    if not valid or not invalid:
        # Otherwise a wrong path would make the example checks silently vanish.
        return [CheckResult("example files found", False, str(examples_dir))]
    results = [
        check_health(base_url),
        check_model_info(base_url),
        check_request_id(base_url),
    ]
    singles = []
    for path in valid:
        result, value = check_valid_example(base_url, path)
        results.append(result)
        singles.append(value)
    results.extend(check_invalid_example(base_url, path) for path in invalid)
    results.append(check_batch(base_url, valid, singles))
    return results


def _load(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, wait for the server, run the checks, report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("base_url", nargs="?", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--wait",
        type=float,
        default=60.0,
        help="seconds to wait for /health to answer 200 (default: 60)",
    )
    parser.add_argument("--examples", type=Path, default=DEFAULT_EXAMPLES_DIR)
    args = parser.parse_args(argv)
    base_url = args.base_url.rstrip("/")

    if not wait_until_ready(base_url, args.wait):
        print(f"FAIL {base_url}/health did not answer 200 within {args.wait:g}s")
        return 1
    try:
        results = run_checks(base_url, args.examples)
    except OSError as exc:
        print(f"FAIL lost the connection to {base_url}: {exc}")
        return 1
    for result in results:
        print(f"{'ok  ' if result.passed else 'FAIL'} {result.name}: {result.detail}")
    failed = sum(not result.passed for result in results)
    print(f"{len(results) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
