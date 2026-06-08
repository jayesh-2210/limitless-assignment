"""
retrieval.py -- turn (filters, time window) into a ranked set of messages.

Implements the plan's "FTS -> vector" graceful degradation (full-text search
always available; embeddings used to re-rank/extend results when an
embedding provider is configured) and resolves the time-window ambiguity the
review flagged (item 4).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional


# ============================================================================
# REVIEW ITEM 4 -- "rolling 7 days" vs "this week" mismatch
#
# The plan's default retrieval window is a rolling 7 days. But a user asking
# "what's pending this week?" is almost certainly thinking in calendar-week
# terms (Mon-Sun, or whatever the tenant's week start is) -- which can
# disagree with "the last 168 hours" right at week boundaries. E.g. on a
# Tuesday, "this week" = since Monday (~1 day of data), but a rolling 7-day
# window reaches back into last week too.
#
# DECISION (the "one-line decision" the review asked for, made explicit):
#   Keep the default retrieval window as a ROLLING 7 days for the general
#   "what's recent" case (matches the plan, and is the simpler/cheaper
#   query -- no timezone/week-start bookkeeping). BUT: when the extracted
#   query filters detect an explicit calendar phrase ("this week", "today",
#   "this month"), we switch to a CALENDAR window anchored at the tenant's
#   local midnight, so the answer matches what the user actually asked for
#   instead of the system's internal default.
#
# In short: rolling-7-days is the *fallback* default, calendar windows are
# used whenever the question makes the calendar framing explicit. This is
# resolved here, in one place, rather than left for retrieval and composer
# code to disagree about independently.
# ============================================================================

DEFAULT_ROLLING_WINDOW = timedelta(days=7)


@dataclass(frozen=True)
class TimeWindow:
    start: datetime
    end: datetime
    kind: str  # 'rolling' | 'calendar_week' | 'calendar_month' | 'calendar_day'


def resolve_time_window(
    *,
    now: datetime,
    calendar_phrase: Optional[str] = None,
    week_start: int = 0,  # 0 = Monday (Python's date.weekday() convention)
) -> TimeWindow:
    """
    Decide which window to use, per the documented decision above.

    `calendar_phrase` is whatever query.py detected in the question
    ('this_week' | 'today' | 'this_month' | None). When None, we fall back
    to the plan's rolling 7-day default.
    """
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    if calendar_phrase == "today":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return TimeWindow(start=start, end=now, kind="calendar_day")

    if calendar_phrase == "this_week":
        days_since_week_start = (now.weekday() - week_start) % 7
        start = (now - timedelta(days=days_since_week_start)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return TimeWindow(start=start, end=now, kind="calendar_week")

    if calendar_phrase == "this_month":
        start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return TimeWindow(start=start, end=now, kind="calendar_month")

    # Fallback: the plan's rolling 7-day default.
    return TimeWindow(start=now - DEFAULT_ROLLING_WINDOW, end=now, kind="rolling")


# ============================================================================
# Retrieval -- FTS first, vector as an enrichment/fallback (graceful
# degradation, per the plan). Both paths are illustrated; a real deployment
# wires these to actual DB calls (see deps.py for the connection plumbing).
# ============================================================================

@dataclass(frozen=True)
class RetrievedMessage:
    message_id: int
    score: float
    source: str  # 'fts' | 'vector'


async def retrieve_messages(
    conn,
    *,
    tenant_id: str,
    entity_id: Optional[int],
    status_dim: Optional[str],
    window: TimeWindow,
    query_text: str,
    embedding: Optional[list[float]] = None,
    limit: int = 25,
) -> list[RetrievedMessage]:
    """
    Degradation order:
      1. Full-text search (`search_vector @@ plainto_tsquery(...)`) -- always
         available, no external dependency, and fast with the GIN index from
         schema.sql.
      2. Vector search -- ONLY attempted if an `embedding` was actually
         computed for the query (i.e. an embedding provider is configured).
         Results are merged with FTS results, deduped by message_id, with
         vector matches filling in past whatever FTS already found.

    This means: no API keys -> FTS-only, fully functional. API keys present
    -> richer, semantically-aware results. Exactly the "system runs with no
    keys" property the acceptance tests require, preserved end to end.
    """
    base_filters = ["tenant_id = $1", "occurred_at >= $2", "occurred_at <= $3"]
    params: list = [tenant_id, window.start, window.end]

    if entity_id is not None:
        params.append(entity_id)
        base_filters.append(f"entity_id = ${len(params)}")
    if status_dim is not None:
        params.append(status_dim)
        base_filters.append(f"status_dim = ${len(params)}")

    where_clause = " AND ".join(base_filters)

    # --- 1) FTS path -------------------------------------------------------
    fts_params = params + [query_text, limit]
    fts_sql = f"""
        SELECT id, ts_rank_cd(search_vector, plainto_tsquery('english', ${len(params) + 1})) AS score
        FROM messages
        WHERE {where_clause}
          AND search_vector @@ plainto_tsquery('english', ${len(params) + 1})
        ORDER BY score DESC
        LIMIT ${len(params) + 2}
    """
    fts_rows = await conn.fetch(fts_sql, *fts_params)
    results: dict[int, RetrievedMessage] = {
        row["id"]: RetrievedMessage(row["id"], float(row["score"]), source="fts")
        for row in fts_rows
    }

    # --- 2) Vector path (only if embedding configured) --------------------
    if embedding is not None:
        remaining = max(limit - len(results), 0)
        if remaining > 0:
            vec_params = params + [embedding, remaining]
            vec_sql = f"""
                SELECT id, 1 - (embedding <=> ${len(params) + 1}) AS score
                FROM messages
                WHERE {where_clause}
                  AND embedding IS NOT NULL
                  AND id NOT IN (SELECT unnest($${len(params) + 3}::bigint[]))
                ORDER BY embedding <=> ${len(params) + 1}
                LIMIT ${len(params) + 2}
            """
            # NOTE: parameter numbering for the NOT IN clause is illustrative;
            # a real implementation would build this with a query builder to
            # avoid the off-by-one risk of hand-rolled positional params.
            existing_ids = list(results.keys()) or [-1]
            vec_rows = await conn.fetch(
                vec_sql.replace(f"$${len(params) + 3}", f"${len(params) + 3}"),
                *vec_params[: len(params) + 2],
                existing_ids,
            )
            for row in vec_rows:
                results.setdefault(
                    row["id"], RetrievedMessage(row["id"], float(row["score"]), source="vector")
                )

    return sorted(results.values(), key=lambda r: r.score, reverse=True)[:limit]
