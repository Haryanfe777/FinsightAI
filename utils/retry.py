"""Retry logic and error handling utilities."""

import logging
from typing import Callable, TypeVar

import requests
from openai import APIConnectionError, APIError, RateLimitError
from tenacity import (
    after_log,
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# Type variable for generic function typing
T = TypeVar("T")


def retry_with_exponential_backoff(
    max_attempts: int = 3, min_wait: int = 2, max_wait: int = 60, multiplier: int = 2
) -> Callable:
    """
    Decorator for exponential backoff retry logic.

    Args:
        max_attempts: Maximum number of retry attempts
        min_wait: Minimum wait time in seconds
        max_wait: Maximum wait time in seconds
        multiplier: Exponential backoff multiplier

    Returns:
        Decorated function with retry logic
    """
    return retry(
        stop=stop_after_attempt(max_attempts),
        wait=wait_exponential(multiplier=multiplier, min=min_wait, max=max_wait),
        retry=retry_if_exception_type(
            (
                requests.exceptions.RequestException,
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
                APIError,
                RateLimitError,
                APIConnectionError,
                ConnectionError,
                TimeoutError,
            )
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        after=after_log(logger, logging.INFO),
        reraise=True,
    )


class RetryableError(Exception):
    """Base class for retryable errors."""


class APITimeoutError(RetryableError):
    """API request timeout error."""


class APIRateLimitError(RetryableError):
    """API rate limit exceeded error."""


class DataFetchError(RetryableError):
    """Error fetching data from external API."""


def safe_api_call(func: Callable[..., T], *args, **kwargs) -> T:
    """
    Safely execute an API call with error handling.

    Args:
        func: Function to execute
        *args: Positional arguments for function
        **kwargs: Keyword arguments for function

    Returns:
        Result of function call

    Raises:
        RetryableError: If error is retryable
        Exception: If error is not retryable
    """
    try:
        return func(*args, **kwargs)
    except requests.exceptions.Timeout as e:
        logger.error(f"API timeout: {e}")
        raise APITimeoutError(f"Request timed out: {e}")
    except requests.exceptions.ConnectionError as e:
        logger.error(f"Connection error: {e}")
        raise DataFetchError(f"Could not connect to API: {e}")
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 429:
            logger.warning(f"Rate limit exceeded: {e}")
            raise APIRateLimitError(f"Rate limit exceeded: {e}")
        elif 500 <= e.response.status_code < 600:
            logger.error(f"Server error: {e}")
            raise DataFetchError(f"Server error: {e}")
        else:
            logger.error(f"HTTP error: {e}")
            raise
    except Exception as e:
        logger.error(f"Unexpected error in API call: {e}")
        raise


def with_fallback(
    primary_func: Callable[..., T], fallback_func: Callable[..., T], *args, **kwargs
) -> T:
    """
    Execute primary function with fallback to alternative function.

    Args:
        primary_func: Primary function to try
        fallback_func: Fallback function if primary fails
        *args: Arguments for functions
        **kwargs: Keyword arguments for functions

    Returns:
        Result from primary or fallback function
    """
    try:
        return primary_func(*args, **kwargs)
    except Exception as e:
        logger.warning(f"Primary function failed: {e}. Trying fallback...")
        try:
            return fallback_func(*args, **kwargs)
        except Exception as fallback_error:
            logger.error(f"Fallback also failed: {fallback_error}")
            raise
