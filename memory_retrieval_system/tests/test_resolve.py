"""
Adversarial tests for resolve.py -- specifically three-or-more-state
timelines, the exact gap the review flagged in item 3.
"""

from datetime import datetime, timedelta, timezone

from app.resolve import TimelineEntry, detect_flip, all_flips_for_dimension

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _entry(message_id: int, days: int, status_dim: str, polarity: int, text: str) -> TimelineEntry:
    return TimelineEntry(
        message_id=message_id,
        occurred_at=T0 + timedelta(days=days),
        status_dim=status_dim,
        polarity=polarity,
        raw_text=text,
    )


def test_three_state_timeline_reports_most_recent_opposite_not_oldest():
    # delayed(-1) -> shipped(+1) -> returned(-1)
    timeline = [
        _entry(1, 0, "fulfillment", -1, "Order delayed"),
        _entry(2, 1, "fulfillment", +1, "Order shipped"),
        _entry(3, 2, "fulfillment", -1, "Order returned"),
    ]

    flip_for_returned = detect_flip(timeline, current_index=2)
    assert flip_for_returned is not None
    # Per the documented decision: report the MOST RECENT opposite-polarity
    # entry ("shipped", id=2) -- not the oldest one ("delayed", id=1).
    assert flip_for_returned.earlier.message_id == 2
    assert flip_for_returned.later.message_id == 3
    assert flip_for_returned.kind == "flip"


def test_flip_detection_skips_same_polarity_entries_to_find_real_disagreement():
    # delayed(-1) -> delayed again(-1) -> shipped(+1)
    timeline = [
        _entry(1, 0, "fulfillment", -1, "Order delayed"),
        _entry(2, 1, "fulfillment", -1, "Still delayed"),
        _entry(3, 2, "fulfillment", +1, "Order shipped"),
    ]
    flip = detect_flip(timeline, current_index=2)
    assert flip is not None
    # Should walk past the reinforcing "still delayed" to either disagreeing
    # entry -- both id=1 and id=2 are valid "most recent disagreement"
    # candidates here since they share polarity; our scan finds the nearer
    # one (id=2).
    assert flip.earlier.message_id == 2


def test_no_flip_reported_for_neutral_or_first_entry():
    timeline = [
        _entry(1, 0, "fulfillment", 0, "Order created"),
        _entry(2, 1, "fulfillment", -1, "Order delayed"),
    ]
    assert detect_flip(timeline, current_index=0) is None  # nothing precedes it
    assert detect_flip(timeline, current_index=1) is None  # no opposite-polarity predecessor (first entry is neutral)


def test_all_flips_for_dimension_returns_full_adjacent_chain():
    timeline = [
        _entry(1, 0, "fulfillment", -1, "Order delayed"),
        _entry(2, 1, "fulfillment", +1, "Order shipped"),
        _entry(3, 2, "fulfillment", -1, "Order returned"),
    ]
    chain = all_flips_for_dimension(timeline, "fulfillment")
    assert [(c.earlier.message_id, c.later.message_id) for c in chain] == [(1, 2), (2, 3)]


def test_detect_flip_ignores_other_status_dimensions():
    timeline = [
        _entry(1, 0, "payment", -1, "Payment failed"),
        _entry(2, 1, "fulfillment", +1, "Order shipped"),
    ]
    # 'shipped' (fulfillment, +1) shouldn't be flipped against the unrelated
    # 'payment failed' (-1) entry just because polarities differ.
    assert detect_flip(timeline, current_index=1) is None
