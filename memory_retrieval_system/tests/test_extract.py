"""
Adversarial tests for extract.py -- exactly the categories the review's
"Bottom Line" calls out before wiring up the API: capitalized non-names,
multi-keyword sentences, and (in test_resolve.py) three-or-more-state
timelines.
"""

from app import extract


# ---------------------------------------------------------------------------
# Review item 1: capitalized non-name words must NOT become person entities.
# ---------------------------------------------------------------------------

def test_capitalized_non_name_is_not_extracted_as_person():
    hits = extract.extract_entities_regex("Order shipped From Warehouse yesterday.")
    person_hits = [e for e in hits if e.entity_type == "person"]
    assert person_hits == [], f"expected no false-positive person entities, got {person_hits}"


def test_capitalized_weekday_and_month_are_not_extracted_as_person():
    hits = extract.extract_entities_regex("We followed up with Monday for January's invoice.")
    assert all(e.entity_type != "person" for e in hits)


def test_real_person_name_is_still_extracted():
    hits = extract.extract_entities_regex("Spoke with Priya about the delay.")
    assert any(e.entity_type == "person" and e.entity_key == "Priya" for e in hits)


def test_order_id_extracted_with_full_confidence_regardless_of_wording():
    hits = extract.extract_entities_regex("Any issues with order #4521?")
    order_hits = [e for e in hits if e.entity_type == "order"]
    assert order_hits == [extract.ExtractedEntity("order", "4521", confidence=1.0)]


# ---------------------------------------------------------------------------
# Review item 2: deterministic, order-independent status-dimension matching.
# ---------------------------------------------------------------------------

def test_status_dimension_picks_earliest_keyword_not_dict_order():
    # "issue" (index 0) must win over "payment" (index 11) and "pending" (index 19)
    assert extract.classify_status_dimension("issue with payment pending") == "issue"


def test_status_dimension_is_stable_when_keyword_order_is_reversed():
    # Same keywords, different order in the sentence -> different, but still
    # deterministic, earliest-position result. Run twice to prove stability
    # (guards against any accidental reliance on set/dict iteration order).
    text = "payment is pending, no issue reported"
    first = extract.classify_status_dimension(text)
    second = extract.classify_status_dimension(text)
    assert first == second == "payment"


def test_status_dimension_returns_none_when_no_keyword_present():
    assert extract.classify_status_dimension("The weather is nice today.") is None


def test_status_dimension_multi_keyword_sentence_is_deterministic_across_calls():
    text = "The shipment was delayed, then the customer filed a complaint about the broken item and a refund issue."
    results = {extract.classify_status_dimension(text) for _ in range(50)}
    assert len(results) == 1, f"classification must be deterministic, got varying results: {results}"
