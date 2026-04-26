from __future__ import annotations

import re
import sys
import threading
import time
from collections import deque
from typing import Callable, TypeVar

from google.genai import errors as genai_errors

T = TypeVar("T")

_RETRY_DELAY_RE = re.compile(r"retryDelay['\"\s:]+(\d+(?:\.\d+)?)s")


class _RateLimiter:
    def __init__(self, max_calls: int = 5, window_seconds: float = 65.0):
        self._max_calls = max_calls
        self._window = window_seconds
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def configure(self, max_calls: int, window_seconds: float = 65.0) -> None:
        with self._lock:
            self._max_calls = max(1, max_calls)
            self._window = window_seconds

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._calls and now - self._calls[0] > self._window:
                    self._calls.popleft()
                if len(self._calls) < self._max_calls:
                    self._calls.append(now)
                    return
                wait = self._window - (now - self._calls[0]) + 0.5

            print(
                f"[rate-throttle] holding call to stay within {self._max_calls}/min; waiting {wait:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(max(wait, 0.5))


_rate_limiter = _RateLimiter()
_configured = False
_config_lock = threading.Lock()


def configure_rate_limit(max_calls: int, window_seconds: float = 65.0) -> None:
    global _configured
    _rate_limiter.configure(max_calls, window_seconds)
    with _config_lock:
        _configured = True


def _ensure_configured() -> None:
    global _configured
    with _config_lock:
        if _configured:
            return
        _configured = True
    try:
        from src.config import get_settings
        settings = get_settings()
        _rate_limiter.configure(settings.requests_per_minute)
    except Exception:
        pass


def _parse_retry_delay(err: Exception, default: float = 30.0, cap: float = 120.0) -> float:
    match = _RETRY_DELAY_RE.search(str(err))
    if match:
        try:
            return min(float(match.group(1)) + 1.0, cap)
        except ValueError:
            pass
    return default


def is_rate_limit(err: Exception) -> bool:
    code = getattr(err, "code", None)
    if code == 429:
        return True
    msg = str(err)
    return "RESOURCE_EXHAUSTED" in msg or "429" in msg


def is_quota_zero(err: Exception) -> bool:
    msg = str(err)
    return "limit: 0" in msg


def call_with_retry(fn: Callable[[], T], max_retries: int = 4) -> T:
    _ensure_configured()

    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        _rate_limiter.acquire()
        try:
            return fn()
        except genai_errors.APIError as e:
            last_error = e
            if is_quota_zero(e):
                raise
            if is_rate_limit(e) and attempt < max_retries:
                delay = _parse_retry_delay(e)
                print(
                    f"[rate-limited] waiting {delay:.0f}s before retry {attempt + 1}/{max_retries}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise

    if last_error is not None:
        raise last_error
    raise RuntimeError("call_with_retry: unreachable")
