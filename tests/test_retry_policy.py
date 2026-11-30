from datetime import datetime, timezone
import pytest
import requests

from clients.retry_policy import (
    RetryPolicy,
    parse_retry_after
)

def make_http_error(
    status_code: int
) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status_code

    return requests.HTTPError(
        f"HTTP {status_code}",
        response=response
    )

# =================================================
# Retry classification
# =================================================

@pytest.mark.parametrize(
    "status_code",
    [429, 500, 502, 503, 504]
)
def test_retryable_http_status(status_code):
    policy = RetryPolicy()

    assert policy.is_retryable(make_http_error(status_code)) is True

@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422]
)
def test_non_retryable_http_status(status_code):
    policy = RetryPolicy()

    assert policy.is_retryable(make_http_error(status_code)) is False

@pytest.mark.parametrize(
    "error",
    [
        requests.Timeout("Timeout"),
        requests.ConnectionError("Disconnected"),
        requests.exceptions.ConnectTimeout("Connect timeout")
    ]
)
def test_retryable_network_error(error):
    assert RetryPolicy().is_retryable(error)

@pytest.mark.parametrize(
    "error",
    [
        ValueError("Invalid input"),
        requests.exceptions.SSLError("Certificate verification failed"),
        requests.exceptions.ProxyError("Proxy failed"),
        requests.RequestException("Unknown request failure")
    ]
)
def test_non_retryable_error(error):
    assert not RetryPolicy().is_retryable(error)

# =================================================
# Exponential Backoff
# =================================================

@pytest.mark.parametrize(
    "attempt,expected",
    [
        (1, 2.0),
        (2, 4.0),
        (3, 8.0),
        (4, 16.0),
        (5, 16.0)
    ]
)
def test_capped_exponential_backoff(
    monkeypatch,
    attempt,
    expected
):

    # Remove randomness to verify the
    # exponential backoff upper bound.
    monkeypatch.setattr(
        "clients.retry_policy.random.uniform",
        lambda lower, upper: upper
    )

    policy = RetryPolicy(
        base_delay=2.0,
        max_backoff=16.0
    )

    assert policy.backoff(attempt) == expected

def test_full_jitter_range():
    policy = RetryPolicy()

    for _ in range(100):
        delay = policy.backoff(attempt=2)

        assert 0 <= delay <= 4.0

# =================================================
# Retry-After
# =================================================

def test_retry_after_seconds():
    assert parse_retry_after("30") == 30.0

def test_retry_after_http_date():
    now = datetime(
        2026, 11, 30,
        12, 0, 0,
        tzinfo=timezone.utc
    )

    result = parse_retry_after(
        "Mon, 30 Nov 2026 12:00:30 GMT",
        now=now
    )

    assert result == 30.0

@pytest.mark.parametrize(
    "value",
    [None, "", "-1", "invalid-date"]
)
def test_invalid_retry_after(value):
    assert parse_retry_after(value) is None

def test_expired_retry_after_date():
    now = datetime(
        2026, 11, 30,
        12, 0, 0,
        tzinfo=timezone.utc
    )

    assert parse_retry_after(
        "Mon, 30 Nov 2026 11:59:00 GMT",
        now=now
    ) == 0.0

# =================================================
# Configuration
# =================================================

@pytest.mark.parametrize(
    "config",
    [
        {"max_attempts": 0},
        {"base_delay": 0},
        {"max_backoff": 1},
        {"max_wait_seconds": 2}
    ]
)
def test_invalid_retry_configuration(config):
    with pytest.raises(ValueError):
        RetryPolicy(**config)
