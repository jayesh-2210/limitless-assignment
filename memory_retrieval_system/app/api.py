"""
api.py -- HTTP surface, wiring extraction -> retrieval -> resolution ->
composition together behind tenant isolation, rate limiting, and tracing.

Every step that the plan review flagged is exercised on the request path
exactly where the review said it mattered:
  - tenant binding (validated BEFORE any SQL)        -> deps.get_tenant_connection
  - extraction with the regex fixes (items 1 & 2)    -> extract.extract_message
  - entity-precedence in query filters (item 5)      -> query.extract_query_filters
  - calendar-aware time windows (item 4)             -> retrieval.resolve_time_window
  - FTS/vector graceful degradation                  -> retrieval.retrieve_messages
  - flip detection with the documented 3+-state rule -> resolve.detect_flip
  - full tracing of the above                        -> tracing.trace_query
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, FastAPI

from . import deps, extract, query, resolve, retrieval, tracing

router = APIRouter()


# ----------------------------------------------------------------------------
# POST /messages -- ingest a message: extract structure, store it.
# ----------------------------------------------------------------------------
@router.post("/messages")
async def ingest_message(
    payload: dict,
    conn=Depends(deps.get_tenant_connection),
    _rl=Depends(deps.enforce_rate_limit),
    embedding_provider=Depends(deps.get_embedding_provider),
):
    text = payload["text"]
    occurred_at = payload.get("occurred_at") or datetime.now(timezone.utc).isoformat()

    # Extraction with both regex fixes applied (extract.py): the entity
    # stoplist (item 1) and the deterministic earliest-keyword status
    # dimension (item 2).
    extraction = extract.extract_message(text)

    # "Message = timestamped event about an entity" -- the plan's core
    # abstraction. We resolve/create the entity row first so every message
    # always points at one (the FK is NOT NULL by design).
    primary_entity = extraction.entities[0] if extraction.entities else extract.ExtractedEntity(
        entity_type="unknown", entity_key="unknown", confidence=0.0
    )
    entity_row = await conn.fetchrow(
        """
        INSERT INTO entities (tenant_id, entity_type, entity_key)
        VALUES (current_setting('app.tenant_id', true), $1, $2)
        ON CONFLICT (tenant_id, entity_type, entity_key) DO UPDATE SET entity_type = EXCLUDED.entity_type
        RETURNING id
        """,
        primary_entity.entity_type,
        primary_entity.entity_key,
    )

    embedding = embedding_provider.embed(text)  # None unless a provider is configured

    message_row = await conn.fetchrow(
        """
        INSERT INTO messages
            (tenant_id, entity_id, occurred_at, raw_text, status_dim, polarity, extraction_method, embedding)
        VALUES (current_setting('app.tenant_id', true), $1, $2, $3, $4, $5, $6, $7)
        RETURNING id
        """,
        entity_row["id"],
        occurred_at,
        text,
        extraction.status_dim,
        extraction.polarity,
        extraction.method,
        embedding,
    )

    return {
        "message_id": message_row["id"],
        "entity": {"type": primary_entity.entity_type, "key": primary_entity.entity_key},
        "status_dim": extraction.status_dim,
        "polarity": extraction.polarity,
        "extraction_method": extraction.method,
    }


# ----------------------------------------------------------------------------
# POST /ask -- answer a natural-language question over the tenant's messages.
# ----------------------------------------------------------------------------
@router.post("/ask")
async def ask_question(
    payload: dict,
    conn=Depends(deps.get_tenant_connection),
    _rl=Depends(deps.enforce_rate_limit),
    embedding_provider=Depends(deps.get_embedding_provider),
    settings: deps.Settings = Depends(deps.get_settings),
):
    question = payload["question"]
    tenant_id = await _current_tenant(conn)

    async with tracing.trace_query(conn, tenant_id=tenant_id, question=question) as trace:
        # Entity-precedence-aware filter extraction (review item 5): a
        # high-confidence entity match (e.g. order id) makes the inferred
        # status_dim ADVISORY only, so "issues with order 4521" still
        # surfaces fulfillment-dimension messages about order 4521.
        filters = query.extract_query_filters(question)
        trace.filters = filters

        entity_id = await _resolve_entity_id(conn, filters)

        # Calendar-aware window resolution (review item 4): "this week"
        # gets a real calendar window; everything else gets the plan's
        # rolling 7-day default.
        window = retrieval.resolve_time_window(
            now=datetime.now(timezone.utc),
            calendar_phrase=filters.calendar_phrase,
        )

        query_embedding = embedding_provider.embed(question)

        retrieved = await retrieval.retrieve_messages(
            conn,
            tenant_id=tenant_id,
            entity_id=entity_id,
            status_dim=filters.effective_status_dim,  # None when entity match suppresses it
            window=window,
            query_text=question,
            embedding=query_embedding,
        )
        trace.retrieved_ids = [r.message_id for r in retrieved]

        timeline = await _load_timeline(conn, [r.message_id for r in retrieved])
        conflicts = _detect_conflicts(timeline)

        composer_mode = "llm" if settings.openai_api_key else "offline"
        trace.composer_mode = composer_mode
        answer = _compose_answer(question, timeline, conflicts, mode=composer_mode)
        trace.answer = answer

    return {
        "answer": answer,
        "filters": {
            "entities": [{"type": e.entity_type, "key": e.entity_key} for e in filters.entities],
            "inferred_status_dim": filters.inferred_status_dim,
            "applied_status_dim": filters.effective_status_dim,
            "time_window": {"start": window.start.isoformat(), "end": window.end.isoformat(), "kind": window.kind},
        },
        "conflicts": [
            {
                "status_dim": c.status_dim,
                "kind": c.kind,
                "earlier_message_id": c.earlier.message_id,
                "later_message_id": c.later.message_id,
            }
            for c in conflicts
        ],
        "retrieved_message_ids": [r.message_id for r in retrieved],
    }


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

async def _current_tenant(conn) -> str:
    row = await conn.fetchrow("SELECT current_setting('app.tenant_id', true) AS tenant_id")
    return row["tenant_id"]


async def _resolve_entity_id(conn, filters: query.QueryFilters):
    """
    Resolve the first recognized entity to a stored entity_id, regardless of
    confidence -- this is a SEPARATE decision from `apply_status_dim_filter`
    in query.py.

    The precedence rule (review item 5) only needs to fire for high-
    confidence, structural matches (order ids etc.) because that's the
    specific failure mode the review described ("issues with order 4521"
    wrongly suppressing fulfillment messages). Scoping retrieval to a known
    entity is plain "search for things about X" behavior and should apply to
    ANY resolvable entity -- including a medium-confidence person-name guess
    like "Rajan" (confidence 0.6). If we restricted scoping to
    high-confidence matches only, "any issues with Rajan?" would never
    narrow to Rajan's messages at all, which is a worse outcome than the one
    the precedence rule prevents.
    """
    for entity in filters.entities:
        row = await conn.fetchrow(
            """
            SELECT id FROM entities
            WHERE tenant_id = current_setting('app.tenant_id', true)
              AND entity_type = $1 AND entity_key = $2
            """,
            entity.entity_type,
            entity.entity_key,
        )
        if row:
            return row["id"]
    return None


async def _load_timeline(conn, message_ids: list[int]) -> list[resolve.TimelineEntry]:
    if not message_ids:
        return []
    rows = await conn.fetch(
        """
        SELECT id, occurred_at, status_dim, polarity, raw_text
        FROM messages
        WHERE tenant_id = current_setting('app.tenant_id', true)
          AND id = ANY($1::bigint[])
        ORDER BY occurred_at ASC
        """,
        message_ids,
    )
    return [
        resolve.TimelineEntry(
            message_id=row["id"],
            occurred_at=row["occurred_at"],
            status_dim=row["status_dim"] or "",
            polarity=row["polarity"] or 0,
            raw_text=row["raw_text"],
        )
        for row in rows
    ]


def _detect_conflicts(timeline: list[resolve.TimelineEntry]) -> list[resolve.Conflict]:
    """
    Run `resolve.detect_flip` (the documented "most-recent-opposite" rule,
    review item 3) for every entry, deduping so each flip is reported once.
    """
    conflicts: list[resolve.Conflict] = []
    seen_pairs: set[tuple[int, int]] = set()
    for i in range(len(timeline)):
        flip = resolve.detect_flip(timeline, i)
        if flip is None:
            continue
        pair = (flip.earlier.message_id, flip.later.message_id)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            conflicts.append(flip)
    return conflicts


def _compose_answer(question, timeline, conflicts, *, mode: str) -> str:
    """
    Offline composer (no LLM): a deterministic, template-based summary --
    this is what makes "the system runs with no API keys" literally true
    end-to-end, including the final answer step, not just retrieval.
    An 'llm' mode would call out to a chat-completions client here using
    the same `timeline`/`conflicts` inputs.
    """
    if not timeline:
        return "I couldn't find any messages matching that question in the configured time window."

    lines = [f"Found {len(timeline)} relevant message(s):"]
    for entry in timeline:
        lines.append(f"- [{entry.occurred_at.isoformat()}] ({entry.status_dim or 'uncategorized'}) {entry.raw_text}")

    if conflicts:
        lines.append("")
        lines.append("Possible conflicts detected (most-recent-opposite rule):")
        for c in conflicts:
            lines.append(
                f"- '{c.earlier.raw_text}' ({c.earlier.occurred_at.isoformat()}) "
                f"vs '{c.later.raw_text}' ({c.later.occurred_at.isoformat()}) on '{c.status_dim}'"
            )

    return "\n".join(lines)


def create_app() -> FastAPI:
    app = FastAPI(title="Memory & Retrieval System")
    app.include_router(router)
    app.state.settings = deps.Settings.from_env()
    # app.state.db_pool / app.state.redis_client are wired up in lifespan
    # startup (omitted here -- infra bootstrapping, not core logic).
    return app
