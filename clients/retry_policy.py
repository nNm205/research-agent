import math
import random

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

RETRYABLE_HTTP_STATUSES = frozenset({
    429,
    500,
    502,
    503,
    504
})

def get_http_status(
    error: requests.RequestException
) -> int | None:
    if isinstance(error, requests.HTTPError):
        if error.response is not None:
            return error.response.status_code

    return None

def parse_retry_after(
    value: str | None,
    now: datetime | None = None
) -> float | None:
    if not value:
        return None

    value = value.strip()

    # Format 1: delay in seconds
    if value.isascii() and value.isdecimal():
        return float(value)

    # Format 2: HTTP date
    try:
        retry_at = parsedate_to_datetime(value)

        if retry_at.tzinfo is None:
            retry_at = retry_at.replace(tzinfo=timezone.utc)

        if now is None:
            now = datetime.now(timezone.utc)

        return max(0.0, (retry_at - now).total_seconds())

    except (ValueError, TypeError, OverflowError):
        return None

@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay: float = 2.0
    max_backoff: float = 16.0
    max_wait_seconds: float = 30.0

    def __post_init__(self):
        if (
            type(self.max_attempts) is not int
            or self.max_attempts < 1
        ):
            raise ValueError("max_attempts must be a positive integer")

        if (
            not math.isfinite(self.base_delay)
            or self.base_delay <= 0
        ):
            raise ValueError("base_delay must be positive and finite")

        if (
            not math.isfinite(self.max_backoff)
            or self.max_backoff < self.base_delay
        ):
            raise ValueError("max_backoff must be >= base_delay")

        if (
            not math.isfinite(self.max_wait_seconds)
            or self.max_wait_seconds < 3
        ):
            raise ValueError("max_wait_seconds must be >= 3")

    def is_retryable(
        self,
        error: Exception
    ) -> bool:
        # Configuration and certificate problems
        # should not be blindly retried.
        if isinstance(
            error,
            (
                requests.exceptions.SSLError,
                requests.exceptions.ProxyError
            )
        ):
            return False

        if isinstance(error, requests.HTTPError):
            status_code = get_http_status(error)

            return status_code in RETRYABLE_HTTP_STATUSES

        if isinstance(
            error,
            (requests.Timeout, requests.ConnectionError)
        ):
            return True

        return False

    def backoff(self, attempt: int) -> float:
        if attempt < 1:
            raise ValueError("attempt must be positive")

        # The delay after failed attempt 1 is the delay before retry 1.
        maximum_delay = min(
            self.max_backoff,
            self.base_delay * (2 ** (attempt - 1))
        )

        # Full Jitter
        return random.uniform(0.0, maximum_delay)

    def retry_after(
        self,
        error: requests.RequestException
    ) -> float | None:
        if (
            isinstance(error, requests.HTTPError)
            and error.response is not None
        ):
            return parse_retry_after(
                error.response.headers.get("Retry-After")
            )

        return None
