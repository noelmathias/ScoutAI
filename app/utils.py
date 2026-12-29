"""Small helpers shared across the application."""

import json
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any

from tenacity import AsyncRetrying, retry_if_result, stop_after_attempt, wait_exponential

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_PLAIN_VALUE = re.compile(r"[^\s\"'=\x00-\x1f]+")


def configure_logging(level: str) -> None:
    """Send application logs to stderr at the given level.

    Call once at startup. Modules log through ``logging.getLogger(__name__)``
    and never configure handlers themselves.
    """
    logging.basicConfig(level=level, format=LOG_FORMAT)
    logging.getLogger("httpx").setLevel(logging.WARNING)  # One line per request otherwise.


def log_fields(event: str, **fields: object) -> str:
    """Format a structured log message: an event name, then ``key=value`` pairs.

    Values containing spaces or special characters are quoted, so that page
    content cannot forge log lines. ``None`` values are left out.
    """
    parts = [event]
    for name, value in fields.items():
        if value is None:
            continue
        text = str(value)
        parts.append(f"{name}={text if _PLAIN_VALUE.fullmatch(text) else json.dumps(text)}")
    return " ".join(parts)


def retry_while(
    should_retry: Callable[[Any], bool],
    attempts: int,
    sleep: Callable[[float], Awaitable[None]],
) -> AsyncRetrying:
    """Call a function again, with growing pauses, while its result asks for it.

    After the last attempt the result is returned as it is; nothing is raised.
    """
    return AsyncRetrying(
        retry=retry_if_result(should_retry),
        stop=stop_after_attempt(attempts),
        wait=wait_exponential(multiplier=1, max=10),
        sleep=sleep,
        retry_error_callback=lambda state: state.outcome.result() if state.outcome else None,
    )
