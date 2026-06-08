"""
deps.py -- FastAPI dependency wiring.

Single place where the "graceful degradation" providers (LLM client,
embedding provider, composer mode) and the cross-cutting concerns (DB
connection + tenant context, rate limiter) get assembled per-request. The
review's item 7 finding ("rate limiting referenced conceptually but no
module named") is closed by importing the concrete `rate_limit` module here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import AsyncIterator, Optional

from fastapi import Header, HTTPException, Request

from . import embeddings, rate_limit, tenant


@dataclass
class Settings:
    database_url: str
    redis_url: str
    openai_api_key: Optional[str]
    rate_limit_per_minute: int

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.environ.get("DATABASE_URL", "postgresql://app_user@localhost/memory"),
            redis_url=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
            openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
            rate_limit_per_minute=int(os.environ.get("RATE_LIMIT_PER_MINUTE", "60")),
        )


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


async def get_db_connection(request: Request) -> AsyncIterator:
    """
    Acquire a pooled connection. Tenant binding happens in
    `get_tenant_connection` below -- deliberately a SEPARATE dependency, so
    "give me a connection" and "give me a tenant-scoped connection" can
    never be confused at a call site.
    """
    pool = request.app.state.db_pool
    async with pool.acquire() as conn:
        yield conn


async def get_tenant_connection(
    request: Request,
    x_tenant_id: str = Header(..., alias="X-Tenant-Id"),
):
    """
    The ONLY supported way to get a connection that's bound to a tenant for
    RLS purposes.

    Ordering matters here exactly as it does in tenant.py: we call
    `tenant.set_tenant`, which validates `x_tenant_id` against the
    allow-list regex BEFORE any SQL referencing it is sent (review item 8).
    A malformed/malicious header value raises `InvalidTenantId`, which we
    translate to a 400 here -- it never reaches the database.
    """
    pool = request.app.state.db_pool
    async with pool.acquire() as conn:
        async with conn.transaction():
            try:
                await tenant.set_tenant(conn, x_tenant_id)
            except tenant.InvalidTenantId:
                raise HTTPException(status_code=400, detail="invalid X-Tenant-Id")
            yield conn


def get_embedding_provider(settings: Settings = None) -> embeddings.EmbeddingProvider:
    settings = settings or Settings.from_env()
    return embeddings.get_embedding_provider(settings.openai_api_key)


async def get_rate_limiter(request: Request) -> rate_limit.RedisRateLimiter:
    settings: Settings = request.app.state.settings
    return rate_limit.get_rate_limiter(
        request.app.state.redis_client,
        limit=settings.rate_limit_per_minute,
        window_seconds=60,
    )


async def enforce_rate_limit(
    request: Request,
    x_tenant_id: str = Header(..., alias="X-Tenant-Id"),
):
    """
    Applied as a route dependency ahead of the handler. Keyed by
    `tenant:route` so one tenant hammering an endpoint can't exhaust another
    tenant's budget -- consistent with the system's tenant-isolation stance
    elsewhere (RLS isolates data; this isolates *capacity*).
    """
    limiter = await get_rate_limiter(request)
    key = f"{x_tenant_id}:{request.url.path}"
    result = await limiter.check(key)
    if not result.allowed:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded",
            headers={"Retry-After": str(result.window_seconds)},
        )
