"""Tiny shim for structlog used when the real package is not installed.

Provides a `get_logger` function returning a very small logger compatible
with typical usage in the codebase.
"""

from __future__ import annotations

import logging
from typing import Any, Callable


def configure(*args, **kwargs):
    """No-op configure compatible with structlog.configure signature."""


class processors:
    class TimeStamper:
        def __init__(self, fmt: str = "iso"):
            self.fmt = fmt

        def __call__(self, logger, method_name, event_dict):
            return event_dict

    class StackInfoRenderer:
        def __call__(self, logger, method_name, event_dict):
            return event_dict

    class format_exc_info:
        def __call__(self, logger, method_name, event_dict):
            return event_dict

    class JSONRenderer:
        def __call__(self, logger, method_name, event_dict):
            return event_dict


class stdlib:
    @staticmethod
    def add_log_level(logger_fn: Callable[..., Any]):
        return logger_fn


def get_logger(name: str = None):
    return logging.getLogger(name or "structlog_stub")


__all__ = ["configure", "processors", "get_logger", "stdlib"]
