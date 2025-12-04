"""Shared retry utility with exponential backoff.

Provides a generic retry function that can be configured with different
exception types for different API providers.
"""

import asyncio
from typing import Callable, Tuple, Type, TypeVar

T = TypeVar("T")


async def retry_with_backoff(
    func: Callable[[], T],
    retryable_exceptions: Tuple[Type[Exception], ...],
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    max_retries: int = 3,
) -> T:
    """Retry an async function with exponential backoff.

    Args:
        func: Async function to retry
        retryable_exceptions: Tuple of exception types that trigger retry
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        max_retries: Maximum number of retry attempts

    Returns:
        Result from the function

    Raises:
        The last exception if all retries are exhausted
    """
    delay = base_delay

    for attempt in range(max_retries + 1):
        try:
            return await func()
        except retryable_exceptions:
            if attempt == max_retries:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, max_delay)

    # This line should never be reached due to the raise in the except block
    # when attempt == max_retries. Including for type checker completeness.
    raise RuntimeError("Unexpected: retry loop completed without returning or raising")
