"""
Runnable demo of the Memory & Retrieval System.

The `app/` package (one level up) is the production-shaped design: FastAPI +
asyncpg + Postgres RLS + Redis, as documented in the README. This `demo/`
package is a SELF-CONTAINED, SQLite-backed version of the exact same pipeline
(extract -> resolve -> store -> retrieve -> compose) so it can be run with
zero external services -- `python run_demo.py` and you have a working app in
your browser.

Every piece of CORE LOGIC (extraction heuristics, conflict detection, query
filter precedence) is imported directly from `app/` -- it is pure Python with
no database dependency, so there is exactly one implementation of "the smart
parts," exercised identically by the demo and by the production design.

Only the STORAGE layer differs (SQLite vs. Postgres+pgvector, in-process
tracing vs. query_traces table, no Redis), and that's called out explicitly
in storage.py.
"""
