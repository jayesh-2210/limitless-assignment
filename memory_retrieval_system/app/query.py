"""
query.py -- turn a user's natural-language question into retrieval filters.

`extract_query_filters` deliberately reuses `extract.extract_message` (the
same heuristics used when ingesting messages) -- the plan calls this out as
"elegant", and it is: one well-tested extraction path instead of two. But
reuse means the *question* text can also trip the status-dimension keyword
matcher, which creates the precedence problem in review item 5. That's the
focus of this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from . import extract


# ============================================================================
# REVIEW ITEM 5 -- extract_query_filters reuse risk / entity precedence
#
# Concrete failure mode from the review:
#   Q: "any issues with order 4521?"
#   - extract_entities_regex finds order:4521  (confidence 1.0 -- exact, structural)
#   - classify_status_dimension finds "issues" -> status_dim = 'issue'
#
#   If the compose/retrieval step applies BOTH filters with equal weight,
#   it ends up searching for "messages about order 4521 AND in the 'issue'
#   dimension" -- which silently drops every fulfillment-dimension message
#   about order 4521 (shipped/delayed/delivered), even though the user
#   pretty clearly wants "everything about order 4521, and by the way is any
#   of it issue-flavored."
#
# DECISION (matches the review's reading of the scoring design, made
# explicit and enforced in code rather than left as an emergent property):
#   - An entity match with confidence >= ENTITY_PRECEDENCE_THRESHOLD makes
#     the inferred status_dim ADVISORY ONLY: it's recorded on the
#     QueryFilters object (and in query_traces, for debugging/analytics) but
#     is NOT used to constrain retrieval. Retrieval scopes by entity alone.
#   - Only when there is NO high-confidence entity match do we let the
#     inferred status_dim actively filter results -- that's the case where
#     it's the best signal we have.
#
# This directly satisfies "entity match taking precedence over the inferred
# dimension filter during resolve/compose" from the review, and keeps
# acceptance test 2 passing by construction rather than by accident.
# ============================================================================

ENTITY_PRECEDENCE_THRESHOLD = 1.0  # only "exact, structural" matches (e.g. order ids) win outright


# Lightweight calendar-phrase detection for retrieval.resolve_time_window
# (review item 4). Kept separate from status-dimension keywords so the two
# concerns can't collide with each other the way entity/status did.
_CALENDAR_PHRASES: tuple[tuple[str, str], ...] = (
    (r"\btoday\b", "today"),
    (r"\bthis week\b", "this_week"),
    (r"\bthis month\b", "this_month"),
)


def _detect_calendar_phrase(text: str) -> Optional[str]:
    lowered = text.lower()
    for pattern, label in _CALENDAR_PHRASES:
        if re.search(pattern, lowered):
            return label
    return None


@dataclass(frozen=True)
class QueryFilters:
    entities: list[extract.ExtractedEntity]
    # The dimension the question's TEXT suggested -- always recorded for
    # tracing/analytics, but only *applied* to retrieval when
    # `apply_status_dim_filter` is True (see below).
    inferred_status_dim: Optional[str]
    apply_status_dim_filter: bool
    calendar_phrase: Optional[str]

    @property
    def effective_status_dim(self) -> Optional[str]:
        """The status_dim retrieval should actually filter on (or None)."""
        return self.inferred_status_dim if self.apply_status_dim_filter else None


def extract_query_filters(question: str, llm_client=None) -> QueryFilters:
    """
    Build retrieval filters from a question, applying the entity-precedence
    rule documented above.

    Re-uses `extract.extract_message` per the plan's design (one extraction
    path for both ingestion and querying) -- the fix is entirely about how
    the *results* of that shared extraction are weighted against each other,
    not about avoiding the reuse.
    """
    extraction = extract.extract_message(question, llm_client=llm_client)

    has_high_confidence_entity = any(
        e.confidence >= ENTITY_PRECEDENCE_THRESHOLD for e in extraction.entities
    )

    return QueryFilters(
        entities=extraction.entities,
        inferred_status_dim=extraction.status_dim,
        # Entity match wins: suppress the dimension filter so fulfillment
        # (or any other dimension's) messages about the matched entity
        # aren't silently excluded just because the question's wording
        # happened to contain another dimension's keyword first.
        apply_status_dim_filter=not has_high_confidence_entity,
        calendar_phrase=_detect_calendar_phrase(question),
    )
