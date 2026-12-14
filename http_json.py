"""JSON over HTTP with retries for temporary failures (standard library only, like rag.py).

rag.py and src/retriever/openai_api.py send every OpenAI request through fetch_json(), so
a rate limit or a brief server or network problem costs a short wait instead of a failed
answer. Errors that a retry can't fix, such as a wrong key or model (401, 404), raise at
once.
"""

import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

# Rate limited, or a server error that usually clears on its own.
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
ATTEMPTS = 4
MAX_DELAY_SECONDS = 30


def retry_delay(error, attempt):
    """Seconds to wait before the next attempt: the server's Retry-After when it sends a
    number of seconds, else 1, 2, 4, ... seconds; never more than MAX_DELAY_SECONDS."""
    header = error.headers.get("Retry-After") if isinstance(error, HTTPError) else None
    try:
        delay = float(header) if header is not None else 2.0**attempt
    except ValueError:
        delay = 2.0**attempt
    return min(max(delay, 0.0), MAX_DELAY_SECONDS)


def fetch_json(request, timeout, attempts=ATTEMPTS, sleep=None):
    """Send a urllib request and return its decoded JSON reply. Retries HTTP 408, 429 and
    5xx responses, timeouts and connection errors up to `attempts` times in all; after the
    last attempt, or for any other HTTP error, that error is raised.
    sleep(seconds) does the waiting; time.sleep when None."""
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in RETRY_STATUS or attempt == attempts - 1:
                raise
            delay = retry_delay(error, attempt)
        except (URLError, TimeoutError) as error:
            if attempt == attempts - 1:
                raise
            delay = retry_delay(error, attempt)
        (sleep or time.sleep)(delay)
    raise ValueError("attempts must be at least 1")
