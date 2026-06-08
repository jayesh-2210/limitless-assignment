"""
tracing.py -- query_traces logger.

The review singles this out as "the right call from day one -- most LLM-app
debugging pain comes from not having this." We treat every answered question
as worth recording: the question, the filters we derived from it (including
the *advisory* status_dim that review item 5 says must not silently filter
results -- recording it lets you later audit whether suppression decisions
were correct), which messages were retrieved, which composer mode answered
it, and how long it took.
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, is_dataclass


def _to_jsonable(value):
    if is_dataclass(value):
        return {k: _to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    return value


@asynccontextmanager
async def trace_query(conn, *, tenant_id: str, question: str):
    """
    Usage:

        async with trace_query(conn, tenant_id=tenant_id, question=q) as trace:
            trace.filters = extract_query_filters(q)
            trace.retrieved_ids = [m.message_id for m in retrieved]
            trace.composer_mode = "offline"
            trace.answer = answer_text

    On exit, writes one row to query_traces with everything that was set,
    plus wall-clock latency -- regardless of whether the body raised, so
    failed queries are traced too (often the most useful traces to have).
    """
    trace = _TraceAccumulator()
    started = time.monotonic()
    try:
        yield trace
    finally:
        latency_ms = int((time.monotonic() - started) * 1000)
        await conn.execute(
            """
            INSERT INTO query_traces
                (tenant_id, question, extracted_filters, retrieved_ids, composer_mode, answer, latency_ms)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            tenant_id,
            question,
            json.dumps(_to_jsonable(trace.filters)) if trace.filters is not None else None,
            trace.retrieved_ids,
            trace.composer_mode,
            trace.answer,
            latency_ms,
        )


class _TraceAccumulator:
    """Plain mutable bag the `with` body fills in as it goes."""

    def __init__(self) -> None:
        self.filters = None
        self.retrieved_ids: list[int] = []
        self.composer_mode: str | None = None
        self.answer: str | None = None
