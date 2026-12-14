"""Tests for utils.retry: backoff decorator, error mapping and fallback."""

from unittest.mock import MagicMock

import pytest
import requests

from utils.retry import (
    APIRateLimitError,
    APITimeoutError,
    DataFetchError,
    retry_with_exponential_backoff,
    safe_api_call,
    with_fallback,
)


def _http_error(status: int) -> requests.exceptions.HTTPError:
    response = MagicMock()
    response.status_code = status
    return requests.exceptions.HTTPError(f"HTTP {status}", response=response)


class TestBackoffDecorator:
    def test_retries_transient_errors_then_succeeds(self):
        calls = {"n": 0}

        @retry_with_exponential_backoff(max_attempts=3, min_wait=0, max_wait=0, multiplier=0)
        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise ConnectionError("temporary")
            return "ok"

        assert flaky() == "ok"
        assert calls["n"] == 3

    def test_gives_up_after_max_attempts(self):
        calls = {"n": 0}

        @retry_with_exponential_backoff(max_attempts=2, min_wait=0, max_wait=0, multiplier=0)
        def always_down():
            calls["n"] += 1
            raise TimeoutError("down")

        with pytest.raises(TimeoutError):
            always_down()
        assert calls["n"] == 2

    def test_does_not_retry_programming_errors(self):
        calls = {"n": 0}

        @retry_with_exponential_backoff(max_attempts=3, min_wait=0, max_wait=0, multiplier=0)
        def bug():
            calls["n"] += 1
            raise ValueError("bad input")

        with pytest.raises(ValueError):
            bug()
        assert calls["n"] == 1


class TestSafeApiCall:
    def test_passes_through_result_and_arguments(self):
        assert safe_api_call(lambda a, b=0: a + b, 2, b=3) == 5

    @pytest.mark.parametrize(
        "error, expected",
        [
            (requests.exceptions.Timeout("slow"), APITimeoutError),
            (requests.exceptions.ConnectionError("refused"), DataFetchError),
            (_http_error(429), APIRateLimitError),
            (_http_error(503), DataFetchError),
            (_http_error(404), requests.exceptions.HTTPError),
            (KeyError("unexpected"), KeyError),
        ],
    )
    def test_maps_errors(self, error, expected):
        def call():
            raise error

        with pytest.raises(expected):
            safe_api_call(call)


class TestWithFallback:
    def test_primary_result_used(self):
        fallback = MagicMock()
        assert with_fallback(lambda x: x * 2, fallback, 4) == 8
        fallback.assert_not_called()

    def test_fallback_used_when_primary_fails(self):
        def primary(_):
            raise RuntimeError("primary down")

        assert with_fallback(primary, lambda x: x + 1, 4) == 5

    def test_raises_when_both_fail(self):
        def fail(_):
            raise RuntimeError("down")

        with pytest.raises(RuntimeError):
            with_fallback(fail, fail, 1)
