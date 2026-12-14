"""Minimal OpenAI HTTP client (standard library only, like rag.py). Temporary failures
are retried by the project root's http_json.py.

Prices are USD per 1M tokens. They were current when this file was written;
check https://openai.com/api/pricing before reporting costs, and pass the price
explicitly in the spec for any model not listed here.
"""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request

from http_json import fetch_json

EMBEDDING_PRICES = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}
# (input, output) per 1M tokens.
CHAT_PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    # Standard tier, from developers.openai.com/api/docs/pricing on 2026-12-06.
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-mini-2026-03-17": (0.75, 4.50),
}


def post(path: str, payload: dict, timeout: float = 60) -> dict:
    """POST a JSON payload to an OpenAI API endpoint and return the JSON reply. Temporary
    failures are retried; the rest become ValueError with the HTTP status or network reason."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError("Set OPENAI_API_KEY (in the environment or .env) to use OpenAI components")
    request = Request(
        f"https://api.openai.com/v1/{path}",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
    )
    try:
        return fetch_json(request, timeout=timeout)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise ValueError(f"OpenAI API returned HTTP {exc.code}: {detail}") from exc
    except (URLError, TimeoutError) as exc:
        reason = getattr(exc, "reason", exc)
        raise ValueError(f"Could not reach the OpenAI API: {reason}") from exc
