"""
resolve.py -- conflict detection over a timeline of messages about one entity.

The review calls the conflict-resolution design "the most defensible part of
the spec": treat polarity flips and explicit human resolutions as the SAME
shape (a `Conflict`), and let a person be the final arbiter rather than
having the system silently pick a winner. We keep that as-is.

What needed tightening (review item 3) was the *definition* of a flip once
a timeline has more than two states -- that's implemented and explained
below.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass(frozen=True)
class TimelineEntry:
    message_id: int
    occurred_at: datetime
    status_dim: str
    polarity: int       # +1 / -1 / 0, from extract.classify_polarity
    raw_text: str


@dataclass(frozen=True)
class Conflict:
    """
    A single flip OR an explicit resolution -- intentionally the same shape,
    per the review's recommendation, so the UI/composer can render both
    uniformly and a human can judge either kind without special-casing.
    """
    status_dim: str
    earlier: TimelineEntry
    later: TimelineEntry
    kind: str  # 'flip' | 'resolution'


# ============================================================================
# REVIEW ITEM 3 -- Polarity-flip definition for 3+ state timelines
#
# The plan said: "a flip is an earlier message with opposite polarity on the
# same status_dim." That's correct for two states, but underspecified once
# you have delayed(-1) -> shipped(+1) -> returned(-1): is the "flip" for the
# `returned` message (a) every earlier message with opposite polarity
# (so both `delayed` AND `shipped` count, even though they disagree with
# each other), or (b) just the most recent prior state before the current
# one flipped again?
#
# DECISION (documented here, not left to the reader to infer):
#   We report the MOST RECENT prior message with opposite polarity on the
#   same status_dim -- i.e. the one immediately preceding the current state
#   in the timeline's "polarity sign changes" -- not the full history of
#   every earlier disagreement.
#
# Rationale:
#   - It matches how a human reading the thread chronologically would
#     describe the situation: "it was marked shipped, but now it's back to
#     returned" -- not "it was both delayed and shipped before this".
#   - It avoids a combinatorial explosion of Conflict objects on long
#     timelines (every negative message would conflict with every positive
#     one => O(n^2) noise).
#   - Acceptance tests 2 and 3 (per the review) are far easier to write
#     deterministically against "most recent opposite" than against "all
#     opposites" -- the latter has no single right answer to assert on.
#
# If a caller genuinely wants the full chain, `all_flips_for_dimension`
# below still exposes every adjacent sign-change pair -- it just doesn't
# conflate "the conflict to show this message" with "the entire history".
# ============================================================================


def detect_flip(
    timeline: list[TimelineEntry],
    current_index: int,
) -> Optional[Conflict]:
    """
    For `timeline[current_index]`, find the MOST RECENT earlier entry on the
    same status_dim with opposite (non-zero) polarity, and return it as a
    `Conflict` of kind 'flip'. Returns None if there's no such entry.

    `timeline` must be sorted ascending by occurred_at -- callers (retrieval
    layer) own that ordering; we don't re-sort here so cost stays O(1) per
    lookup rather than O(n log n) per call.
    """
    current = timeline[current_index]
    if current.polarity == 0:
        return None  # neutral statements don't participate in flips

    for i in range(current_index - 1, -1, -1):
        candidate = timeline[i]
        if candidate.status_dim != current.status_dim:
            continue
        if candidate.polarity == 0:
            continue
        if candidate.polarity != current.polarity:
            return Conflict(
                status_dim=current.status_dim,
                earlier=candidate,
                later=current,
                kind="flip",
            )
        # Same polarity as `current`: this is a *reinforcing* prior message,
        # not a flip -- keep walking backwards past it to find the actual
        # most-recent disagreement (this is what makes 3+-state timelines
        # work correctly: delayed(-1) -> shipped(+1) -> returned(-1) reports
        # `shipped` as the flip for `returned`, not `delayed`).
        continue

    return None


def all_flips_for_dimension(timeline: list[TimelineEntry], status_dim: str) -> list[Conflict]:
    """
    Full chain of adjacent sign-changes for one status_dim -- exposed for
    callers that explicitly want timeline history/audit views (e.g. "show me
    everything that changed about this order's fulfillment status"), as
    distinct from "what's the one conflict to surface for this message"
    (that's `detect_flip`). Keeping these separate avoids the ambiguity the
    review flagged: each function now answers exactly one question.
    """
    relevant = [e for e in timeline if e.status_dim == status_dim and e.polarity != 0]
    flips: list[Conflict] = []
    for i in range(1, len(relevant)):
        if relevant[i].polarity != relevant[i - 1].polarity:
            flips.append(Conflict(status_dim, relevant[i - 1], relevant[i], kind="flip"))
    return flips


def make_resolution(
    status_dim: str,
    earlier: TimelineEntry,
    later: TimelineEntry,
) -> Conflict:
    """
    Wrap an explicit human resolution in the same `Conflict` shape as a
    detected flip (per the review's recommendation). `kind='resolution'`
    is the only difference -- composer/UI code can treat both uniformly and
    just vary the label shown to the end user.
    """
    return Conflict(status_dim=status_dim, earlier=earlier, later=later, kind="resolution")
