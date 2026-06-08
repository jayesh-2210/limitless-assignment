"""
server.py -- FastAPI app that wires the SQLite demo together and serves a
minimal chat UI.

This is the SAME pipeline as app/api.py (extract -> resolve -> store ->
filter -> retrieve -> resolve conflicts -> compose -> trace), reusing the
exact same pure-Python core-logic modules (`app.extract`, `app.resolve`,
`app.query`, `app.retrieval.resolve_time_window`). Only the storage and
transport are swapped for something that runs with zero setup.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

# Make the sibling `app` package importable when this file is run directly
# (e.g. via `python run_demo.py`) as well as when imported as a package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import extract, query, resolve, retrieval  # noqa: E402  (see sys.path tweak above)
from demo import seed_data, storage  # noqa: E402

DB_PATH = os.environ.get("DEMO_DB_PATH", str(Path(__file__).resolve().parent / "demo.sqlite3"))
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Memory & Retrieval System -- Demo")
store = storage.Store(DB_PATH)


# ----------------------------------------------------------------------------
# Seed both fictional companies on first run (idempotent: skip a tenant that
# already has messages). This is what makes "works for 2 different fictional
# companies with different vocabularies and team structures" something you
# can see immediately on `python run_demo.py`, not something you have to set
# up by hand.
# ----------------------------------------------------------------------------
def _seed_if_empty() -> None:
    seed = seed_data.build_seed()
    for tenant_id, company in seed.items():
        if store.recent_messages(tenant_id, limit=1):
            continue
        for author, occurred_at, text in company["messages"]:
            _ingest(tenant_id=tenant_id, author=author, text=text, occurred_at=occurred_at)


def _ingest(*, tenant_id: str, author: str, text: str, occurred_at: str) -> storage.StoredMessage:
    """
    Shared ingestion path for both seed data and live user messages --
    exactly the "extract -> resolve -> store" sequence from app/api.py,
    with the SAME extraction module (and therefore the SAME review-item-1
    and review-item-2 fixes) doing the work.
    """
    extraction = extract.extract_message(text)

    primary = (
        extraction.entities[0]
        if extraction.entities
        else extract.ExtractedEntity(entity_type="note", entity_key=author.split()[0].lower(), confidence=0.0)
    )
    entity_id = store.get_or_create_entity(tenant_id, primary.entity_type, primary.entity_key)

    message_id = store.insert_message(
        tenant_id=tenant_id,
        entity_id=entity_id,
        author=author,
        occurred_at=occurred_at,
        raw_text=text,
        status_dim=extraction.status_dim,
        polarity=extraction.polarity,
        extraction_method=extraction.method,
    )
    return store.load_by_ids(tenant_id, [message_id])[0]


_seed_if_empty()


# ----------------------------------------------------------------------------
# Request/response models
# ----------------------------------------------------------------------------
class SendMessageRequest(BaseModel):
    tenant_id: str
    author: str
    text: str


class AskRequest(BaseModel):
    tenant_id: str
    question: str


# ----------------------------------------------------------------------------
# Routes -- static UI
# ----------------------------------------------------------------------------
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/companies")
def list_companies():
    seed = seed_data.build_seed()
    return [
        {
            "tenant_id": tenant_id,
            "display_name": c["display_name"],
            "kind": c["kind"],
            "team": c["team"],
        }
        for tenant_id, c in seed.items()
    ]


# ----------------------------------------------------------------------------
# Routes -- messages
# ----------------------------------------------------------------------------
def _validate_tenant(tenant_id: str) -> str:
    """
    Same allow-list check as app/tenant.py -- and applied at the same point
    in the flow: BEFORE the value is used to build any query. The production
    design additionally enforces this at the database layer via RLS+FORCE
    (see schema.sql); this demo can't do that with SQLite, so this check is
    the only gate. That asymmetry is exactly why RLS is the right call for
    production and a regex check alone is only acceptable for a local demo.
    """
    from app.tenant import validate_tenant_id, InvalidTenantId

    try:
        return validate_tenant_id(tenant_id)
    except InvalidTenantId:
        raise HTTPException(status_code=400, detail="invalid tenant id")


@app.get("/api/messages")
def get_messages(tenant_id: str, limit: int = 50):
    tenant_id = _validate_tenant(tenant_id)
    msgs = store.recent_messages(tenant_id, limit=limit)
    return [_message_json(m) for m in msgs]


@app.post("/api/messages")
def post_message(payload: SendMessageRequest):
    tenant_id = _validate_tenant(payload.tenant_id)
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="message text is required")
    occurred_at = datetime.now(timezone.utc).isoformat()
    stored = _ingest(tenant_id=tenant_id, author=payload.author or "Anonymous", text=payload.text, occurred_at=occurred_at)
    return _message_json(stored)


def _message_json(m: storage.StoredMessage) -> dict:
    return {
        "id": m.id,
        "author": m.author,
        "occurred_at": m.occurred_at,
        "text": m.raw_text,
        "entity": {"type": m.entity_type, "key": m.entity_key},
        "status_dim": m.status_dim,
        "polarity": m.polarity,
        "extraction_method": m.extraction_method,
    }


# ----------------------------------------------------------------------------
# Routes -- ask a question
# ----------------------------------------------------------------------------
@app.post("/api/ask")
def ask(payload: AskRequest):
    tenant_id = _validate_tenant(payload.tenant_id)
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")

    started = time.monotonic()

    # Same entity-precedence-aware filter extraction as app/query.py
    # (review item 5): a high-confidence entity match suppresses the
    # inferred status_dim filter so it stays advisory, not restrictive.
    filters = query.extract_query_filters(question)

    # NOTE: this is a SEPARATE decision from the entity-precedence rule above.
    # Precedence (review item 5) is about whether a *high-confidence,
    # structural* entity match should suppress the inferred status_dim
    # filter -- it deliberately only fires for confidence >= 1.0 (order ids
    # etc.), because that's the case the review's failure example hinged on.
    # Scoping retrieval to a known entity is a different, more permissive
    # question: ANY recognized entity -- including a medium-confidence
    # person-name match like "Rajan" (0.6) -- should narrow results to that
    # entity's messages if we can resolve it, because that's just normal,
    # useful "search for things about X" behavior. Conflating the two would
    # mean "any issues with Rajan?" never scopes to Rajan at all.
    entity_id = None
    for entity in filters.entities:
        found = store.find_entity(tenant_id, entity.entity_type, entity.entity_key)
        if found is not None:
            entity_id = found
            break

    # Same calendar-aware time window resolution as retrieval.py (review
    # item 4): "this week" gets a real calendar window.
    window = retrieval.resolve_time_window(
        now=datetime.now(timezone.utc),
        calendar_phrase=filters.calendar_phrase,
    )

    retrieved = store.search_messages(
        tenant_id=tenant_id,
        entity_id=entity_id,
        status_dim=filters.effective_status_dim,
        window_start=window.start.isoformat(),
        window_end=window.end.isoformat(),
        query_text=question,
    )

    timeline = [
        resolve.TimelineEntry(
            message_id=m.id,
            occurred_at=datetime.fromisoformat(m.occurred_at),
            status_dim=m.status_dim or "",
            polarity=m.polarity,
            raw_text=m.raw_text,
        )
        for m in sorted(retrieved, key=lambda m: m.occurred_at)
    ]
    conflicts = _detect_conflicts(timeline)

    answer = _compose_answer(retrieved, conflicts)
    composer_mode = "offline"  # no LLM key configured in the demo, by design

    latency_ms = storage.timer_ms_since(started)
    extracted_filters_json = {
        "entities": [{"type": e.entity_type, "key": e.entity_key, "confidence": e.confidence} for e in filters.entities],
        "inferred_status_dim": filters.inferred_status_dim,
        "applied_status_dim": filters.effective_status_dim,
        "calendar_phrase": filters.calendar_phrase,
        "time_window": {"start": window.start.isoformat(), "end": window.end.isoformat(), "kind": window.kind},
    }
    store.record_trace(
        tenant_id=tenant_id,
        question=question,
        extracted_filters=extracted_filters_json,
        retrieved_ids=[m.id for m in retrieved],
        composer_mode=composer_mode,
        answer=answer,
        latency_ms=latency_ms,
    )

    return JSONResponse(
        {
            "answer": answer,
            "sources": [_message_json(m) for m in retrieved],
            "conflicts": [
                {
                    "status_dim": c.status_dim,
                    "kind": c.kind,
                    "earlier": {"id": c.earlier.message_id, "text": c.earlier.raw_text, "at": c.earlier.occurred_at.isoformat()},
                    "later": {"id": c.later.message_id, "text": c.later.raw_text, "at": c.later.occurred_at.isoformat()},
                }
                for c in conflicts
            ],
            "filters": extracted_filters_json,
            "latency_ms": latency_ms,
        }
    )


def _detect_conflicts(timeline: list[resolve.TimelineEntry]) -> list[resolve.Conflict]:
    """Identical 'most-recent-opposite' rule as app/api.py (review item 3)."""
    conflicts: list[resolve.Conflict] = []
    seen: set[tuple[int, int]] = set()
    for i in range(len(timeline)):
        flip = resolve.detect_flip(timeline, i)
        if flip is not None:
            pair = (flip.earlier.message_id, flip.later.message_id)
            if pair not in seen:
                seen.add(pair)
                conflicts.append(flip)
    return conflicts


def _compose_answer(sources: list[storage.StoredMessage], conflicts: list[resolve.Conflict]) -> str:
    """
    Offline, template-based composer -- the exact degradation path
    app/api.py documents ("the system runs with no API keys, including the
    final answer step"). Cites every message it draws on by id/author/time
    so the answer is "specific and sourced," per the assignment brief.
    """
    if not sources:
        return "I couldn't find any messages matching that question in the relevant time window."

    ordered = sorted(sources, key=lambda m: m.occurred_at)
    lines = [f"Based on {len(ordered)} message(s):"]
    for m in ordered:
        when = _format_when(m.occurred_at)
        lines.append(f'  - [{m.author}, {when}] "{m.raw_text}"  (source #{m.id})')

    if conflicts:
        lines.append("")
        lines.append("Note -- status changed direction during this period:")
        for c in conflicts:
            lines.append(
                f'  - "{c.earlier.raw_text}" (#{c.earlier.message_id}, {_format_when(c.earlier.occurred_at.isoformat())}) '
                f'-> later: "{c.later.raw_text}" (#{c.later.message_id}, {_format_when(c.later.occurred_at.isoformat())})'
            )
    return "\n".join(lines)


def _format_when(iso_ts: str) -> str:
    try:
        dt = datetime.fromisoformat(iso_ts)
        return dt.strftime("%a %b %d, %H:%M")
    except ValueError:
        return iso_ts
