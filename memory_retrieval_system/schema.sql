-- ============================================================================
-- Memory & Retrieval System -- database schema
--
-- Core abstraction (kept exactly as recommended by the plan review):
--   "A message is a timestamped event about an entity."
-- Every other concept (resolution, conflict detection, retrieval) is a view
-- over this one fact, so the schema is intentionally narrow.
-- ============================================================================

-- pgvector gives us a real vector column for the "FTS -> vector" degradation
-- path described in the plan (full-text search first, embeddings as a
-- richer fallback when an embedding provider is configured).
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ----------------------------------------------------------------------------
-- entities: the "thing" a message is about (an order, a customer, a shipment…)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS entities (
    id          BIGSERIAL PRIMARY KEY,
    tenant_id   TEXT NOT NULL,
    entity_type TEXT NOT NULL,           -- e.g. 'order', 'person', 'shipment'
    entity_key  TEXT NOT NULL,           -- e.g. '4521', 'warehouse-12'
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, entity_type, entity_key)
);

-- ----------------------------------------------------------------------------
-- messages: the timestamped events themselves
--
-- REVIEW ITEM 6 (embedding dimension hardcoded to 1536):
--   1536 is the output size of OpenAI's text-embedding-3-small/ada-002.
--   That is fine for the demo, but it is a *migration-level* commitment --
--   swapping embedding providers/models with a different dimensionality
--   means adding a new vector column and migrating data, not a config
--   change. We record that decision here, in the schema, where a future
--   maintainer will actually trip over it.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS messages (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     TEXT NOT NULL,
    entity_id     BIGINT NOT NULL REFERENCES entities(id),
    occurred_at   TIMESTAMPTZ NOT NULL,        -- when the *event* happened
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    raw_text      TEXT NOT NULL,
    status_dim    TEXT,                        -- e.g. 'fulfillment', 'issue', 'payment'
    polarity      SMALLINT,                    -- +1 / -1 / 0 (see resolve.py)
    extraction_method TEXT NOT NULL DEFAULT 'regex',  -- 'regex' | 'llm' (degradation trail)
    -- NOTE (review item 6): column is fixed at 1536 dims. Changing embedding
    -- models to a different dimensionality requires: (a) a new column such as
    -- embedding_768, (b) a backfill migration, (c) a dual-read cutover. This
    -- is intentionally NOT abstracted away -- pgvector requires a fixed size.
    embedding     vector(1536),
    search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', raw_text)) STORED
);

CREATE INDEX IF NOT EXISTS idx_messages_tenant_entity ON messages (tenant_id, entity_id);
CREATE INDEX IF NOT EXISTS idx_messages_occurred_at   ON messages (tenant_id, occurred_at);
CREATE INDEX IF NOT EXISTS idx_messages_search_vector ON messages USING GIN (search_vector);
-- ivfflat needs ANALYZE after data load; fine for a demo-scale dataset.
CREATE INDEX IF NOT EXISTS idx_messages_embedding ON messages USING ivfflat (embedding vector_cosine_ops);

-- ----------------------------------------------------------------------------
-- query_traces: full request/response/intermediate-state log for every
-- question answered. The review correctly calls this out as the highest
-- leverage debugging investment for an LLM app -- we create it from day one,
-- not as an afterthought once something goes wrong in prod.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS query_traces (
    id              BIGSERIAL PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    question        TEXT NOT NULL,
    extracted_filters JSONB,      -- output of extract_query_filters()
    retrieved_ids   BIGINT[],     -- message ids returned to the composer
    composer_mode   TEXT,         -- 'llm' | 'offline'
    answer          TEXT,
    latency_ms      INTEGER
);

CREATE INDEX IF NOT EXISTS idx_query_traces_tenant ON query_traces (tenant_id, created_at);

-- ============================================================================
-- TENANT ISOLATION -- Row Level Security
--
-- The review's point on this is exactly right: RLS with FORCE plus a
-- dedicated, non-bypassing application role is what makes isolation
-- *provable* rather than "trust every WHERE clause in the codebase forever."
-- We apply that literally:
--   1. A low-privilege `app_user` role that is NOT a superuser and does NOT
--      have BYPASSRLS.
--   2. RLS enabled AND FORCED on every tenant-scoped table (FORCE matters --
--      without it, the table owner still bypasses RLS).
--   3. Policies keyed off current_setting('app.tenant_id', true), which is
--      set per-request via tenant.py::set_tenant() -- and ONLY after that
--      module validates the tenant id against a strict allow-list regex
--      (see review item 8 / tenant.py for why ordering matters here).
-- ============================================================================

DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'app_user') THEN
        CREATE ROLE app_user LOGIN PASSWORD 'change_me_in_deployment' NOBYPASSRLS;
    END IF;
END$$;

GRANT SELECT, INSERT, UPDATE ON entities, messages, query_traces TO app_user;
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO app_user;

ALTER TABLE entities     ENABLE ROW LEVEL SECURITY;
ALTER TABLE entities     FORCE  ROW LEVEL SECURITY;   -- FORCE: even the owner is bound by RLS
ALTER TABLE messages     ENABLE ROW LEVEL SECURITY;
ALTER TABLE messages     FORCE  ROW LEVEL SECURITY;
ALTER TABLE query_traces ENABLE ROW LEVEL SECURITY;
ALTER TABLE query_traces FORCE  ROW LEVEL SECURITY;

-- current_setting(..., true) returns NULL instead of raising when unset, so a
-- forgotten set_tenant() call fails CLOSED (no rows match NULL = tenant_id)
-- rather than open.
DROP POLICY IF EXISTS tenant_isolation_entities ON entities;
CREATE POLICY tenant_isolation_entities ON entities
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS tenant_isolation_messages ON messages;
CREATE POLICY tenant_isolation_messages ON messages
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));

DROP POLICY IF EXISTS tenant_isolation_query_traces ON query_traces;
CREATE POLICY tenant_isolation_query_traces ON query_traces
    USING (tenant_id = current_setting('app.tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.tenant_id', true));
