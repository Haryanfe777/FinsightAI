"""Tiny shim for slowapi to allow tests to run when the real package is not installed.

This provides a minimal subset used by the project:
- `Limiter` class (no real rate limiting)
- `_rate_limit_exceeded_handler` exception handler
- a simple `Limiter` decorator placeholder
"""

from __future__ import annotations

from typing import Callable

from .errors import RateLimitExceeded
from .util import get_remote_address


class Limiter:
    def __init__(self, key_func: Callable = None):
        self.key_func = key_func or (lambda req: "anonymous")

    def __call__(self, *args, **kwargs):
        # acts as a no-op decorator or callable for the app
        def identity(fn):
            return fn

        return identity

    def limit(self, key: str):
        # Return a decorator that is a no-op; signature matches slowapi usage
        def decorator(fn):
            return fn

        return decorator


def _rate_limit_exceeded_handler(request, exc):
    # lightweight handler compatible with FastAPI's exception handler API
    from fastapi.responses import PlainTextResponse

    return PlainTextResponse("Too Many Requests", status_code=429)


__all__ = ["Limiter", "_rate_limit_exceeded_handler", "get_remote_address", "RateLimitExceeded"]
