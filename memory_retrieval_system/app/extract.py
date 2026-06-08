"""
extract.py -- turn raw message text into structured (entity, status_dim,
polarity) triples.

Implements the plan's "graceful degradation" idea for extraction: try cheap,
deterministic regex heuristics first; fall back to an LLM only when the
regex path can't confidently produce an answer (or isn't configured). This
is what lets the whole system run with zero API keys, which the acceptance
tests require.

This module is also where the review's two sharpest findings live (items 1
and 2), so both fixes are implemented -- and explained -- inline below.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


# ============================================================================
# REVIEW ITEM 1 -- Entity regex collisions
#
# Original heuristic: r"(from|with|for|to) ([A-Z][a-z]+)"
# Problem: it matches ANY capitalized word after one of those prepositions,
# including ordinary capitalized nouns at the start of a clause -- e.g.
#   "Order shipped From Warehouse"  ->  wrongly extracted as person:Warehouse
#
# Fix (two layers, either is sufficient on its own, together they're robust):
#   (a) STOPLIST -- common capitalized non-name nouns that show up in this
#       domain (Warehouse, Order, Invoice, Customer, Support, Team, ...).
#       If the captured word is in the stoplist, we don't treat it as a
#       person/entity name.
#   (b) KNOWN ENTITY-TYPE WORDS -- if the captured word is itself the name
#       of an entity *type* the system tracks (order, shipment, ticket...),
#       it's almost certainly a noun describing the sentence's structure,
#       not somebody's name, so we skip it too.
#
# Both checks are case-insensitive comparisons against small, easily
# extended sets -- intentionally simple and auditable rather than "smart."
# ============================================================================

# Capitalized words that commonly follow from/with/for/to in this domain but
# are NOT person names. Extend this list as new false positives are found in
# production traces (query_traces makes those easy to spot).
_ENTITY_NAME_STOPLIST = frozenset(
    word.lower()
    for word in (
        "Warehouse", "Order", "Invoice", "Customer", "Support", "Team",
        "Shipping", "Billing", "Account", "System", "Sales", "Returns",
        "Fulfillment", "Logistics", "Carrier", "Vendor", "Department",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
        "Sunday", "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    )
)

# Words that name an entity *type* the system models. A capitalized word
# matching one of these is structural ("for Order #123"), not a person name.
_KNOWN_ENTITY_TYPES = frozenset({"order", "shipment", "ticket", "invoice", "customer", "person"})

_ENTITY_PATTERN = re.compile(r"\b(?:from|with|for|to)\s+([A-Z][a-z]+)\b")

# Order id pattern: "order 4521", "order #4521", "Order# 4521" -- this is
# unambiguous (digits don't collide with names) so it needs no stoplist.
_ORDER_ID_PATTERN = re.compile(r"\border\s*#?\s*(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ExtractedEntity:
    entity_type: str
    entity_key: str
    # 1.0 for an exact, structural match (order id); lower for heuristic
    # name-style matches. This score is what query.py leans on to make
    # entity matches dominate inferred-dimension filters (review item 5).
    confidence: float


def _is_probable_person_name(word: str) -> bool:
    """
    Apply the two-layer filter described above. Returns False for words that
    look capitalized-but-structural rather than like a person's name.
    """
    lowered = word.lower()
    if lowered in _ENTITY_NAME_STOPLIST:
        return False
    if lowered in _KNOWN_ENTITY_TYPES:
        return False
    return True


def extract_entities_regex(text: str) -> list[ExtractedEntity]:
    """
    Cheap, deterministic, no-API-key entity extraction.

    Order ids are matched first and are always trusted (digits can't collide
    with capitalized-noun false positives). Person-name-shaped matches go
    through `_is_probable_person_name` so "Order shipped From Warehouse"
    no longer yields person:warehouse.
    """
    entities: list[ExtractedEntity] = []

    for match in _ORDER_ID_PATTERN.finditer(text):
        entities.append(ExtractedEntity("order", match.group(1), confidence=1.0))

    for match in _ENTITY_PATTERN.finditer(text):
        candidate = match.group(1)
        if _is_probable_person_name(candidate):
            entities.append(ExtractedEntity("person", candidate, confidence=0.6))
        # else: silently dropped -- this is the fix for review item 1.
        # (Logged at the call site via query_traces so false negatives are
        # visible too, not just swallowed.)

    return entities


def extract_entities(text: str, llm_client=None) -> list[ExtractedEntity]:
    """
    Degradation entry point: regex first; LLM fallback only if regex finds
    nothing AND an LLM client is actually configured. This keeps the system
    fully functional with no API keys (regex-only), while letting a
    configured deployment do better on harder inputs.
    """
    regex_hits = extract_entities_regex(text)
    if regex_hits or llm_client is None:
        return regex_hits

    # LLM fallback path -- intentionally isolated so it can be unit-tested
    # with a fake client and never executes in the no-API-key demo path.
    return _extract_entities_llm(text, llm_client)


def _extract_entities_llm(text: str, llm_client) -> list[ExtractedEntity]:
    """
    LLM-backed extraction fallback. Kept deliberately thin: the LLM is asked
    to return the same (entity_type, entity_key) shape the regex path
    produces, so downstream code never has to know which path ran (the
    `extraction_method` column on `messages` records that for tracing).
    """
    response = llm_client.extract_entities(text)
    return [
        ExtractedEntity(item["entity_type"], item["entity_key"], confidence=0.5)
        for item in response
    ]


# ============================================================================
# REVIEW ITEM 2 -- Status dimension ambiguity
#
# Original heuristic: "scan a {dimension: [keywords]} dict and return the
# first dimension whose keyword appears" -- which is order-dependent on
# *dict iteration order*, an implementation detail that shouldn't drive
# product behavior. "issue with payment pending" could resolve to `issue`
# or `payment` depending on incidental dict ordering.
#
# Fix: make the decision deterministic and meaningful by picking the
# dimension whose keyword appears EARLIEST in the text (lowest match index).
# Ties (two keywords starting at the same position -- effectively impossible
# for distinct keyword strings, but we still need a rule) are broken by a
# fixed PRIORITY_ORDER tuple, so the result never depends on dict/set
# iteration order.
# ============================================================================

# Keyword lists per status dimension. Order within each list doesn't matter
# (we search for earliest *position*, not earliest *list entry*).
_STATUS_DIM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "issue": ("issue", "problem", "complaint", "broken", "defect"),
    "payment": ("payment", "paid", "invoice", "refund", "charge", "billing"),
    # "down" / "running" / "downtime" are added here so a MANUFACTURER's
    # operational vocabulary ("line 2 down", "back up and running") lands in
    # the same "fulfillment" (operational-status) dimension as a TRADING
    # FIRM's "shipped"/"delivered" -- two different vocabularies describing
    # the same underlying concept ("is the operation running as expected?").
    # This is exactly the kind of per-tenant vocabulary mapping a production
    # system would tune; the demo hard-codes a small, deliberately overlapping
    # set so both companies' threads classify coherently out of the box.
    "fulfillment": ("shipped", "delivered", "pending", "delayed", "fulfilled", "returned", "dispatch", "down", "running", "downtime"),
}

# Fixed tie-break order: used ONLY when two keywords from different
# dimensions start at the exact same character offset (degenerate case).
# Declaring it explicitly -- rather than relying on dict ordering -- is the
# whole point: the behavior is now a documented decision, not an accident.
_STATUS_DIM_PRIORITY_ORDER: tuple[str, ...] = ("issue", "payment", "fulfillment")


def classify_status_dimension(text: str) -> Optional[str]:
    """
    Return the status dimension whose keyword occurs EARLIEST in `text`,
    breaking ties via `_STATUS_DIM_PRIORITY_ORDER`. Returns None if no
    keyword from any dimension appears.

    Example: "issue with payment pending"
        "issue"   first appears at index 0
        "payment" first appears at index 11
        "pending" first appears at index 19
      -> earliest match is "issue" at index 0  =>  returns "issue"

    This is deterministic regardless of dict ordering, Python version, or
    set hashing -- the same input always produces the same output, which is
    a prerequisite for writing meaningful regression tests against it.
    """
    lowered = text.lower()
    best_dim: Optional[str] = None
    best_index: Optional[int] = None

    for dim in _STATUS_DIM_PRIORITY_ORDER:
        for keyword in _STATUS_DIM_KEYWORDS[dim]:
            index = lowered.find(keyword)
            if index == -1:
                continue
            if best_index is None or index < best_index:
                best_index, best_dim = index, dim
            elif index == best_index and best_dim is not None:
                # True tie on position: keep whichever dimension comes first
                # in _STATUS_DIM_PRIORITY_ORDER (we're iterating in that
                # order already, and `<` above is strict, so the earlier
                # dimension is naturally retained). No action needed --
                # this branch exists only to document the rule explicitly.
                pass

    return best_dim


# ============================================================================
# Polarity classification -- feeds resolve.py's flip detection.
# +1 = positive/resolved-ish state, -1 = negative/problem state, 0 = neutral.
# Kept intentionally small and explicit; this is exactly the kind of
# heuristic the review flags as needing adversarial unit tests (see
# tests/test_extract.py).
# ============================================================================

# "running" / "back up" / "restored" / "normal" extend the positive set to
# cover manufacturing-floor language ("line 2 back up and running", "defect
# rate back to normal") -- the same sentiment as "delivered"/"resolved" in
# trading-firm language, just spelled differently. This is the deliberate
# "different vocabularies, same underlying signal" property the assignment
# asks the demo to show.
_POSITIVE_WORDS = ("delivered", "resolved", "shipped", "paid", "fulfilled", "completed", "running", "back up", "restored", "normal")
# "down" / "failure" / "halted" are the operational-floor mirror of
# "delayed"/"broken" -- needed so "line 2 down ... belt failure" registers as
# negative polarity the same way "shipment delayed" does for a trading firm.
_NEGATIVE_WORDS = ("delayed", "pending", "issue", "problem", "broken", "returned", "refused", "failed", "down", "failure", "halted")


def classify_polarity(text: str) -> int:
    lowered = text.lower()
    has_positive = any(word in lowered for word in _POSITIVE_WORDS)
    has_negative = any(word in lowered for word in _NEGATIVE_WORDS)
    if has_positive and not has_negative:
        return 1
    if has_negative and not has_positive:
        return -1
    return 0


@dataclass(frozen=True)
class ExtractionResult:
    entities: list[ExtractedEntity]
    status_dim: Optional[str]
    polarity: int
    method: str  # 'regex' | 'llm' -- recorded on messages.extraction_method


def extract_message(text: str, llm_client=None) -> ExtractionResult:
    """Single entry point used when ingesting a message (see api.py)."""
    entities = extract_entities_regex(text)
    method = "regex"
    if not entities and llm_client is not None:
        entities = _extract_entities_llm(text, llm_client)
        method = "llm"

    return ExtractionResult(
        entities=entities,
        status_dim=classify_status_dimension(text),
        polarity=classify_polarity(text),
        method=method,
    )
