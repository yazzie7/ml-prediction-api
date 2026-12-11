"""Exit 0 if the API's ``/health`` endpoint answers 200, otherwise exit 1.

Docker's ``HEALTHCHECK`` runs this inside the container::

    python -m ml_api.healthcheck [URL]

The slim Python base image has no ``curl`` or ``wget``, and installing one
just for this would add size and attack surface, so the check uses only the
standard library. Because ``/health`` answers 503 when the model failed to
load, a container without a usable model is reported as unhealthy, not just
one whose server is down.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from collections.abc import Sequence

#: Where the API listens inside the container (see the Dockerfile).
DEFAULT_URL = "http://127.0.0.1:8000/health"

#: Seconds to wait for an answer. Docker's own timeout should be longer.
DEFAULT_TIMEOUT = 3.0


def is_healthy(url: str = DEFAULT_URL, timeout: float = DEFAULT_TIMEOUT) -> bool:
    """Return True only if ``url`` answers with HTTP 200 within ``timeout``.

    Every failure (connection refused, timeout, a 4xx/5xx status) counts as
    unhealthy rather than raising: the caller only needs a yes or no.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        # HTTPError (non-2xx), refused connections and timeouts all land here.
        return False


def main(argv: Sequence[str] | None = None) -> int:
    """Check the URL given as the first argument (or the default)."""
    args = sys.argv[1:] if argv is None else argv
    url = args[0] if args else DEFAULT_URL
    return 0 if is_healthy(url) else 1


if __name__ == "__main__":
    sys.exit(main())
