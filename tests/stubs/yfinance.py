"""Minimal stub for yfinance to avoid importing the real package during tests.

This stub provides a `Ticker` class with a `history` method returning an
object compatible with the small subset used by the codebase.
"""

from __future__ import annotations

from typing import Any, Dict


class _HistoryStub:
    def __init__(self):
        self._empty = True

    @property
    def empty(self) -> bool:
        return self._empty

    def tail(self, n: int):
        return self

    def reset_index(self):
        return self

    def to_dict(self, orient: str = "records"):
        return []

    def __getitem__(self, item):
        # Return an object with `.iloc` that behaves safely when not used
        class _Col:
            @property
            def iloc(self):
                return []

        return _Col()


class Ticker:
    def __init__(self, symbol: str):
        self.symbol = symbol

    def history(self, period: str = "1mo") -> _HistoryStub:
        return _HistoryStub()

    @property
    def info(self) -> Dict[str, Any]:
        return {}


def download(*args, **kwargs):
    return {}


__all__ = ["Ticker", "download"]
