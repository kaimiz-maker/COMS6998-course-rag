"""Tests for http_json.py and the OpenAI calls that use it. Offline: urlopen is replaced by
scripted replies, and waits are recorded instead of slept.
Run from the project root:  python -m unittest tests.test_http_json
"""

import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.request import Request

import http_json
import rag
from src.retriever import openai_api

REQUEST = Request("https://api.example.test/v1/chat", data=b"{}")
OK = {"choices": []}


def http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return HTTPError(REQUEST.full_url, code, "error", headers, io.BytesIO(b"details"))


def reply(payload):
    """A urlopen() result whose body is the JSON payload."""
    return io.BytesIO(json.dumps(payload).encode("utf-8"))


class FetchJsonTest(unittest.TestCase):
    def fetch(self, outcomes, **options):
        """Run fetch_json against scripted outcomes; return (result or error, urlopen calls,
        waits)."""
        waits = []
        with patch("http_json.urlopen", side_effect=outcomes) as urlopen:
            try:
                result = http_json.fetch_json(REQUEST, 5, sleep=waits.append, **options)
            except (HTTPError, URLError) as error:
                result = error
        return result, urlopen.call_count, waits

    def test_success_needs_one_call(self):
        self.assertEqual(self.fetch([reply(OK)]), (OK, 1, []))

    def test_temporary_failures_are_retried_with_backoff(self):
        outcomes = [http_error(503), URLError("reset"), TimeoutError(), reply(OK)]
        self.assertEqual(self.fetch(outcomes), (OK, 4, [1.0, 2.0, 4.0]))

    def test_retry_after_is_honored_and_capped(self):
        result, _, waits = self.fetch([http_error(429, "3"), http_error(429, "600"), reply(OK)])
        self.assertEqual((result, waits), (OK, [3.0, http_json.MAX_DELAY_SECONDS]))
        _, _, waits = self.fetch([http_error(429, "Wed, 21 Oct 2026 07:28:00 GMT"), reply(OK)])
        self.assertEqual(waits, [1.0])

    def test_permanent_errors_are_not_retried(self):
        for code in (400, 401, 404):
            with self.subTest(code=code):
                result, calls, waits = self.fetch([http_error(code), reply(OK)])
                self.assertEqual((result.code, calls, waits), (code, 1, []))

    def test_the_last_failure_is_raised(self):
        result, calls, waits = self.fetch([http_error(500)] * 3, attempts=3)
        self.assertEqual((result.code, calls, len(waits)), (500, 3, 2))


class OpenAICallersTest(unittest.TestCase):
    """rag.generate_answer and openai_api.post retry, and keep their error messages."""

    def setUp(self):
        environment = patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
        environment.start()
        self.addCleanup(environment.stop)
        sleep = patch("http_json.time.sleep")
        sleep.start()
        self.addCleanup(sleep.stop)

    def test_generate_answer_survives_a_rate_limit(self):
        content = {"route": "answer", "answer": "BM25 ranks keywords [1].", "citation_ids": [1]}
        message = {"finish_reason": "stop", "message": {"content": json.dumps(content)}}
        outcomes = [http_error(429), reply({"choices": [message]})]
        with patch("http_json.urlopen", side_effect=outcomes):
            self.assertEqual(rag.generate_answer("What is BM25?", [], "test-model"), content)

    def test_generate_answer_reports_lasting_failures(self):
        with patch("http_json.urlopen", side_effect=[http_error(401)]):
            with self.assertRaisesRegex(ValueError, "HTTP 401. Check the model"):
                rag.generate_answer("What is BM25?", [], "test-model")
        with patch("http_json.urlopen", side_effect=[URLError("no route")] * http_json.ATTEMPTS):
            with self.assertRaisesRegex(ValueError, "Could not reach the OpenAI API: no route"):
                rag.generate_answer("What is BM25?", [], "test-model")

    def test_post_retries_and_reports(self):
        with patch("http_json.urlopen", side_effect=[http_error(502), reply(OK)]):
            self.assertEqual(openai_api.post("chat/completions", {}), OK)
        with patch("http_json.urlopen", side_effect=[http_error(404)]):
            with self.assertRaisesRegex(ValueError, "HTTP 404: details"):
                openai_api.post("chat/completions", {})


if __name__ == "__main__":
    unittest.main()
