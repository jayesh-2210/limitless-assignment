# Memory & Retrieval System

A small service that stores timestamped messages about entities (orders,
customers, shipments...), answers natural-language questions over them, and
surfaces conflicts when an entity's status changes direction over time.

Core abstraction (kept exactly as the plan intended): **a message is a
timestamped event about an entity**. Resolution, conflict detection, and
retrieval are all just views over that one fact.

## Layout

```
memory_retrieval_system/
  schema.sql          Postgres schema: entities, messages, query_traces, RLS policies
  app/
    tenant.py         Tenant validation + RLS context (set_config)
    extract.py        Entity / status-dimension / polarity extraction (regex -> LLM)
    resolve.py        Polarity-flip / conflict detection over a timeline
    retrieval.py      Time-window resolution + FTS/vector retrieval (graceful degradation)
    query.py          Question -> retrieval filters (entity-precedence rule)
    embeddings.py     Optional embedding provider wrapper (1536-dim, OpenAI-compatible)
    rate_limit.py     Redis fixed-window rate limiter
    tracing.py        query_traces logger (full request tracing from day one)
    deps.py           FastAPI dependency wiring
    api.py            HTTP endpoints: POST /messages, POST /ask
  tests/
    test_extract.py   Adversarial tests: capitalized non-names, multi-keyword sentences
    test_resolve.py   Adversarial tests: three-or-more-state timelines
```

## Design choices kept as-is (per the review)

- **"Message = timestamped event about an entity"** as the one core
  abstraction everything else derives from.
- **Graceful degradation everywhere**: regex extraction before LLM, full-text
  search before vector search, an offline template composer before an LLM
  composer. The system is fully functional with zero API keys.
- **RLS with `FORCE` plus a non-bypassing `app_user` role** for tenant
  isolation that's provable from the schema, not just "trust the WHERE
  clause."
- **`query_traces` from day one**, recording the question, derived filters,
  retrieved message ids, composer mode, answer, and latency for every
  request.

## How each review finding was addressed

Each item below is also explained in-line, next to the code it affects —
search for "REVIEW ITEM N" in the corresponding file.

1. **Entity regex collisions** (`app/extract.py`) — the original
   `(from|with|for|to) ([A-Z][a-z]+)` pattern matched any capitalized word,
   so "Order shipped From Warehouse" produced `person:Warehouse`. Fixed with
   two layers: a stoplist of common capitalized domain nouns (Warehouse,
   Order, Monday, January, ...) and a check against known entity-type names.
   Order ids are matched separately and trusted at full confidence since
   digits can't collide with name-shaped false positives.

2. **Status-dimension ambiguity** (`app/extract.py:classify_status_dimension`)
   — replaced "first dict match wins" (which silently depended on iteration
   order) with "earliest keyword position in the text wins," with a fixed,
   documented `_STATUS_DIM_PRIORITY_ORDER` tuple as the tie-break. The result
   is now deterministic and testable — see
   `test_status_dimension_picks_earliest_keyword_not_dict_order`.

3. **Polarity-flip definition for 3+ state timelines** (`app/resolve.py`) —
   documented the decision explicitly: `detect_flip` reports the **most
   recent** prior message with opposite polarity on the same `status_dim`
   (so `delayed -> shipped -> returned` reports `shipped` as the flip for
   `returned`, not `delayed`), matching how a person would narrate the
   timeline. A separate `all_flips_for_dimension` exposes the full
   adjacent-pair chain for audit/history views, so the two questions ("what's
   the one conflict for this message" vs. "show me the whole history") are
   never conflated.

4. **Rolling 7-day window vs. "this week"** (`app/retrieval.py:resolve_time_window`)
   — documented decision: rolling 7 days remains the default (matches the
   plan, simplest query), but when the question contains an explicit calendar
   phrase ("this week", "today", "this month"), the window switches to a real
   calendar window anchored at local midnight / week start, so the answer
   matches what the user actually asked.

5. **`extract_query_filters` reuse risk / entity precedence** (`app/query.py`)
   — a high-confidence (structural, e.g. order-id) entity match now makes the
   inferred `status_dim` **advisory only**: it's recorded (and traced) but
   does not constrain retrieval. So "any issues with order 4521?" returns all
   of order 4521's messages — fulfillment included — rather than silently
   filtering down to only "issue"-dimension messages. See
   `QueryFilters.effective_status_dim` and `ENTITY_PRECEDENCE_THRESHOLD`.

6. **Embedding dimension hardcoded to 1536** (`app/embeddings.py`,
   `schema.sql`) — left as `vector(1536)` (pgvector requires a fixed size),
   but the assumption is centralized in `EMBEDDING_DIM`, asserted at runtime
   by the provider wrapper, and called out in both files as a
   migration-level commitment (new column + backfill + cutover, not a config
   change).

7. **Missing rate-limiting module** (`app/rate_limit.py`) — added a small
   Redis-backed fixed-window limiter (atomic `INCR`+`EXPIRE` via Lua),
   wired into `deps.py` as `enforce_rate_limit`, keyed per
   `tenant:route` so it's consistent with the system's tenant-scoping
   philosophy.

8. **Tenant validation ordering** (`app/tenant.py`, `app/deps.py`) —
   `set_tenant()` validates the tenant id against `^[a-z0-9_-]{1,64}$`
   *before* any SQL referencing it is built or sent, and the validated value
   is still passed as a bound parameter to `set_config` (defense in depth).
   `deps.get_tenant_connection` is the only dependency that produces a
   tenant-scoped connection, so this path can't be bypassed by accident.

## Tests

```
cd memory_retrieval_system
python3 -m pytest tests/ -q
```

`tests/test_extract.py` and `tests/test_resolve.py` specifically target the
"adversarial inputs" the review's bottom line called out before wiring up the
API: capitalized non-names, multi-keyword sentences, and three-or-more-state
timelines. All 13 tests pass.

## Running

Requires Postgres (with `pgvector` and `pg_trgm`) and Redis.

```
psql "$DATABASE_URL" -f schema.sql
uvicorn app.api:create_app --factory
```

Environment variables (see `app/deps.py:Settings`): `DATABASE_URL`,
`REDIS_URL`, `OPENAI_API_KEY` (optional — leave unset to run the fully
offline regex+FTS+template-composer path), `RATE_LIMIT_PER_MINUTE`.

Requests must include an `X-Tenant-Id` header matching `^[a-z0-9_-]{1,64}$`.
