"""Give every request an ID and write one access-log line for it.

Each response carries an ``X-Request-ID`` header. A client may send its own
ID (for example one its load balancer already assigned) and gets the same
value back; otherwise the API makes a new one. The same ID appears in the log
line for the request, so a client reporting a failed call can quote the ID
and an operator can find exactly that request in the logs.

The log line goes to the ``ml_api.access`` logger at INFO, and has the
method, path, status code, duration in milliseconds and request ID::

    POST /predict 200 3.1ms request_id=6f1c...

An exception that escapes a route is logged with its traceback and the
request ID, and the client gets a plain 500 that still has the header.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse

#: Header that carries the request ID, in both directions.
REQUEST_ID_HEADER = "X-Request-ID"

#: Client IDs the API accepts as they are. Anything else is replaced, so a
#: client cannot write newlines or other control characters into the logs
#: and cannot make a log line arbitrarily long.
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")

access_logger = logging.getLogger("ml_api.access")

CallNext = Callable[[Request], Awaitable[Response]]


def request_id_from(header_value: str | None) -> str:
    """Return the client's request ID if it is safe to log, else a new one."""
    if header_value is not None and _VALID_REQUEST_ID.fullmatch(header_value):
        return header_value
    return uuid.uuid4().hex


async def log_requests(request: Request, call_next: CallNext) -> Response:
    """HTTP middleware: tag the request with an ID, time it and log it.

    The ID is also stored on ``request.state.request_id`` for routes that
    want to log it themselves.
    """
    request_id = request_id_from(request.headers.get(REQUEST_ID_HEADER))
    request.state.request_id = request_id
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        # Without this, Starlette's own handler answers the 500, after this
        # middleware, so the response would lack the ID and the log line
        # would never be written.
        access_logger.exception("Unhandled error, request_id=%s", request_id)
        response = JSONResponse(
            {"detail": "Internal Server Error"},
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
    duration_ms = (time.perf_counter() - started) * 1000
    response.headers[REQUEST_ID_HEADER] = request_id
    access_logger.info(
        "%s %s %d %.1fms request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        request_id,
    )
    return response
