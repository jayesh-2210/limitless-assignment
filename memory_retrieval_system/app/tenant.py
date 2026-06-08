"""
tenant.py -- per-request tenant context for Postgres Row Level Security.

REVIEW ITEM 8 (tenant validation ordering / SQL injection via set_config):
    `set_config('app.tenant_id', <value>, true)` is executed as a plain SQL
    statement. Postgres GUCs are NOT parameterizable the normal way for
    every code path, so a naive implementation ends up string-building SQL:

        await conn.execute(f"SELECT set_config('app.tenant_id', '{tenant_id}', true)")

    If `tenant_id` ever comes from user input (subdomain, header, JWT claim,
    etc.) and is NOT validated first, that is a textbook SQL injection --
    "it's just a GUC" does not make string concatenation into SQL safe.

    The fix is simple but easy to get backwards: validate BEFORE you ever
    touch the database, and make the validated value the *only* thing that
    can reach set_config. This module enforces that ordering structurally:
    `set_tenant()` is the single entry point, and it raises before issuing
    any SQL if the tenant id doesn't match the allow-list pattern.
"""

from __future__ import annotations

import re

# Allow-list pattern from the plan: lowercase alphanumerics, underscore and
# hyphen, 1-64 chars. Anything else (quotes, semicolons, whitespace,
# backslashes, unicode homoglyphs...) is rejected outright.
_TENANT_ID_PATTERN = re.compile(r"^[a-z0-9_-]{1,64}$")


class InvalidTenantId(ValueError):
    """Raised when a tenant id fails the allow-list check."""


def validate_tenant_id(tenant_id: str) -> str:
    """
    Validate `tenant_id` against the allow-list regex and return it unchanged
    on success.

    This is intentionally the ONLY function in the codebase that is allowed
    to declare a tenant id "safe to use in SQL". Every call site that needs
    to set the RLS context must route through here first -- see set_tenant()
    below, which makes that the only path available.
    """
    if not isinstance(tenant_id, str) or not _TENANT_ID_PATTERN.match(tenant_id):
        # Deliberately vague in the exception message: don't echo back
        # attacker-controlled strings into logs/responses verbatim.
        raise InvalidTenantId("tenant id failed validation")
    return tenant_id


async def set_tenant(conn, tenant_id: str) -> None:
    """
    Set the `app.tenant_id` GUC for the current connection/transaction, which
    the RLS policies in schema.sql key off of.

    Ordering is the whole point of this function:
      1. validate_tenant_id() runs FIRST and raises on anything suspicious.
      2. Only the validated value is interpolated into the SQL sent to
         Postgres -- and even then, we use `set_config` with a *parameter*
         for the value (asyncpg/psycopg both support this), so the
         validation is defense-in-depth on top of proper parameterization,
         not a substitute for it.

    `is_local=true` (third arg to set_config) scopes the setting to the
    current transaction, so it can never leak across pooled connections
    between requests -- a second, independent layer of tenant isolation.
    """
    safe_tenant_id = validate_tenant_id(tenant_id)  # <-- raises BEFORE any SQL runs

    # set_config(setting_name, new_value, is_local) -- both args after the
    # name are passed as bound parameters, never f-string'd into the query.
    await conn.execute(
        "SELECT set_config('app.tenant_id', $1, true)",
        safe_tenant_id,
    )


async def current_tenant(conn) -> str | None:
    """Read back the tenant currently bound to this connection (debug/tests)."""
    row = await conn.fetchrow("SELECT current_setting('app.tenant_id', true) AS tenant_id")
    return row["tenant_id"] if row else None
