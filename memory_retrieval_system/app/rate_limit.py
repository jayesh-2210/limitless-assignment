"""
rate_limit.py -- Redis-backed rate limiting client wrapper.

REVIEW ITEM 7 (rate limiting module missing from the file list):
    The plan's `deps.py` referenced rate limiting conceptually but never
    named the module that actually talks to Redis. This file is that
    module -- a small, dedicated wrapper so `deps.py` has something concrete
    to construct and inject, and so rate-limit logic isn't scattered across
    request handlers.

    Algorithm: fixed-window counter via INCR + EXPIRE. This is the simplest
    correct approach for a demo (slightly bursty at window edges compared to
    a sliding-window/token-bucket scheme, but trivial to reason about, test,
    and explain -- appropriate for the system's stated scope).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    limit: int
    window_seconds: int


class RedisRateLimiter:
    """
    Fixed-window rate limiter keyed by an arbitrary string (typically
    `f"{tenant_id}:{route}"` so limits are enforced per tenant per
    endpoint -- consistent with the rest of the system's tenant-scoping).
    """

    def __init__(self, redis_client, *, limit: int, window_seconds: int):
        self._redis = redis_client
        self._limit = limit
        self._window_seconds = window_seconds

    async def check(self, key: str) -> RateLimitResult:
        """
        Atomically increment the counter for `key` and check it against the
        configured limit. Uses a Lua script via EVAL so the
        increment-then-maybe-expire sequence is atomic -- avoiding the
        classic race where two requests both see counter==1 and both set an
        expiry, leaking the window length.
        """
        redis_key = f"ratelimit:{key}"
        # KEYS[1] = redis_key, ARGV[1] = window_seconds
        lua = """
            local current = redis.call("INCR", KEYS[1])
            if current == 1 then
                redis.call("EXPIRE", KEYS[1], ARGV[1])
            end
            return current
        """
        current = await self._redis.eval(lua, 1, redis_key, self._window_seconds)
        allowed = current <= self._limit
        remaining = max(self._limit - current, 0)
        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            limit=self._limit,
            window_seconds=self._window_seconds,
        )


def get_rate_limiter(redis_client, *, limit: int = 60, window_seconds: int = 60) -> RedisRateLimiter:
    """Factory used by deps.py -- centralizes the default limit/window."""
    return RedisRateLimiter(redis_client, limit=limit, window_seconds=window_seconds)
