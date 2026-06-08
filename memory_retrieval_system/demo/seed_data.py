"""
seed_data.py -- two fictional companies with deliberately different
vocabularies and team structures, per the assignment ("It needs to work for
2 different fictional companies with different vocabularies and team
structures -- a manufacturer and a trading firm, for example").

Both datasets are written to deliberately exercise the same mechanisms:
  - a polarity flip (line down -> back up; shipment delayed -> delivered)
  - an issue raised then resolved (a 'flip' AND a 'resolution', same shape)
  - a payment-pending thread (for "what's pending this week?")
  - a person name that should extract cleanly (Rajan / Sharma)
  - capitalized domain nouns that must NOT be mis-extracted as people
    (Warehouse, Customs, Monday, ...) -- a live demo of review item 1.

Timestamps are anchored to "this week" relative to whenever the demo is
seeded, so "what's pending this week?" / "this week" calendar-phrase
handling (review item 4) has something real to bite into.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def build_seed(now: datetime | None = None) -> dict:
    """
    Anchor every message in the PAST relative to `now`, counting backwards
    from "today" -- e.g. days_ago=0 is today, days_ago=5 is five days ago.
    This is deliberate: seed data tied to a fixed "this week, Mon-Fri"
    calendar range breaks the moment "today" happens to BE Monday (every
    seeded Tue-Fri message would land in the future and get excluded by any
    retrieval window, default rolling-7-day or otherwise). Counting
    backwards from `now` guarantees every message is retrievable regardless
    of which day of the week the demo happens to be run on.

    A SECOND, subtler trap lives in how `days_ago=0` ("today") messages get
    their time-of-day: naively anchoring "today" at a fixed wall-clock hour
    (e.g. 17:00) and then shifting the WHOLE anchor day back by one whenever
    that hour hasn't happened yet (`if anchor > now: anchor -= 1 day`) makes
    EVERY "today" message land on YESTERDAY's date whenever the demo is run
    before that hour. That's invisible most of the time (a rolling 7-day
    window doesn't care which side of midnight a message falls on) -- but it
    silently breaks "this week" calendar-phrase queries (review item 4):
    `resolve_time_window` anchors "this week" at TODAY 00:00 local, so a
    message that *should* read as "today" but is actually dated "yesterday"
    falls just outside that window, and "what's pending this week?" /
    "how was line 2 this week?" come back empty -- not because retrieval is
    broken, but because the seed data quietly lied about what day "today" was.

    The fix: never shift the *date*. Compute each message's timestamp from
    `now - days_ago` directly (so its date is always correct), and only clamp
    the *hour* for `days_ago == 0` to something guaranteed <= `now` (so
    "today's" messages don't appear to be from the future). For days_ago >= 1
    the date is already strictly earlier than today, so any hour is safely in
    the past -- no clamping needed there.
    """
    now = now or datetime.now(timezone.utc)

    def at(days_ago: int, hour: int) -> str:
        day = now - timedelta(days=days_ago)
        if days_ago == 0:
            # Guarantee "today" messages stay dated today AND stay in the
            # past relative to `now` -- whichever is earlier of the intended
            # narrative hour or "an hour before right now" wins. This is what
            # keeps the seeded "today" thread inside a "this week" calendar
            # window no matter what time of day the demo happens to start.
            hour = min(hour, max(now.hour - 1, 0))
        return day.replace(hour=hour, minute=0, second=0, microsecond=0).isoformat()

    return {
        # ------------------------------------------------------------------
        # Company A: a MANUFACTURER. Team talks in shifts, lines, defects,
        # suppliers, maintenance contracts. Vocabulary is physical/operational.
        # ------------------------------------------------------------------
        "northwind": {
            "display_name": "Northwind Manufacturing",
            "kind": "manufacturer",
            "team": ["Dana (Plant Manager)", "Leo (Line Supervisor)", "Priya (Procurement Lead)"],
            # NOTE on phrasing: the regex extractor (extract.py) only recognizes
            # a person/org entity when it follows "from/with/for/to <Name>" --
            # that's the review-item-1 stoplist trade-off (precision over
            # recall). So every message meant to be retrievable "about Rajan"
            # or "about Acme Steel" is deliberately phrased with that
            # preposition ("from Rajan", "with Rajan", "to Acme Steel"); a
            # message like "Rajan flagged an issue..." would silently fall
            # back to a generic "note" entity and never surface for "any
            # issues with Rajan?" -- a realistic gap the demo intentionally
            # avoids hitting, the same way a careful writer avoids it.
            "messages": [
                ("Dana",  at(5, 8),  "Line 2 went down for 2 hours this morning after a belt failure on the conveyor."),
                ("Leo",   at(5, 11), "Spoke with Rajan from Apex Maintenance about renewing the service contract."),
                ("Priya", at(5, 14), "Payment pending to Acme Steel for last month's coil delivery, invoice #3391."),
                ("Leo",   at(4, 9),  "Line 2 is back up and running smoothly after the belt replacement, completed a full shift without any trouble."),
                ("Dana",  at(4, 13), "Defect rate on line 1 climbed to 4% overnight, the QA team is investigating."),
                ("Leo",   at(3, 10), "Got word from Rajan flagging an issue with the maintenance invoice -- the labor hours look double-billed."),
                ("Priya", at(3, 15), "Order #7781 of raw aluminum shipped from Acme Steel, expected Thursday."),
                ("Priya", at(2, 11), "Got an issue note from Acme Steel about mismatched PO references on the last shipment."),
                ("Dana",  at(2, 9),  "Line 1 defect rate is back to normal (0.8%) after the recalibration on Tuesday."),
                ("Leo",   at(2, 16), "Order #7781 delivered to the Chennai warehouse this afternoon, all pallets intact."),
                ("Priya", at(1, 11), "Heard back from Rajan -- the invoice mix-up is cleared up and the contract renewal is confirmed, all sorted now."),
                ("Dana",  at(1, 14), "Payment to Acme Steel for invoice #3391 went out this afternoon, marked as paid."),
                ("Leo",   at(0, 9),  "Heads up: planned downtime on line 2 next week for the quarterly inspection."),
            ],
        },
        # ------------------------------------------------------------------
        # Company B: a TRADING FIRM. Team talks in deals, clients, contracts,
        # shipments and invoices -- overlapping domain (shipments, payments)
        # but a completely different register/vocabulary and cast of people,
        # which is exactly what should make the two tenants stay cleanly
        # separated (and a great demo of RLS-style isolation: same kinds of
        # questions, completely different, non-overlapping answers).
        # ------------------------------------------------------------------
        "veridian": {
            "display_name": "Veridian Trading",
            "kind": "trading firm",
            "team": ["Maria (Sales Lead)", "Omar (Operations)", "Noor (Client Relations)"],
            # Same phrasing discipline as Northwind above: messages meant to
            # resolve to "person:Sharma" use "from/with Sharma" so the regex
            # extractor actually links them to that entity. The order-#4521
            # thread is kept deliberately separate (no "with Sharma" phrasing
            # alongside the order id) so those messages resolve to
            # "order:4521" instead -- letting "how is order 4521 doing?" and
            # "any issues with Sharma?" each scope to the entity the question
            # is actually asking about, rather than colliding on one message.
            "messages": [
                ("Maria", at(5, 9),  "Closed the deal with Hassan Traders for the Q3 supply contract -- great win to start the week."),
                ("Omar",  at(5, 12), "Payment pending from Sharma for invoice #2290, due by Friday."),
                ("Noor",  at(4, 10), "Order #4521 shipped to Sharma's warehouse in Dubai, ETA Wednesday."),
                ("Noor",  at(4, 15), "Heard from Sharma about an issue with the recent shipment -- a quantity mismatch, short by 12 units."),
                ("Omar",  at(3, 9),  "Cleared up the mismatch with Sharma -- the shipment was a counting error on our side, all corrected and confirmed now."),
                ("Maria", at(3, 13), "Contract signed with Meridian Foods for next quarter's produce supply."),
                ("Omar",  at(2, 10), "Order #4521 delayed at customs -- waiting on clearance documents from the broker."),
                ("Noor",  at(2, 14), "Payment from Sharma for invoice #2290 came through and is marked as paid."),
                ("Omar",  at(1, 9),  "Order #4521 delivered to Sharma successfully -- customs cleared first thing this morning."),
                ("Maria", at(1, 12), "Following up with Hassan Traders on the contract renewal for next year."),
                ("Noor",  at(0, 16), "Quick reminder: a couple of shipments are still pending confirmation before the week wraps up."),
            ],
        },
    }
