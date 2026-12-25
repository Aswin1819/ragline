"""Retry with exponential backoff, shared by the runtime and components."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger("ragline")
T = TypeVar("T")


def with_retries(fn: Callable[[], T], max_retries: int, backoff: float, what: str) -> T:
    """Retry transient failures with exponential backoff (backoff * 2^attempt)."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - we re-raise after the last attempt
            if attempt == max_retries:
                raise
            delay = backoff * (2**attempt)
            log.warning("%s failed (%s); retry %d/%d in %.1fs", what, e, attempt + 1, max_retries, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")
