"""Rule extractor unit tests — each rule should produce the expected (category,
key, value) tuples on canonical phrasings.
"""

from __future__ import annotations

import pytest

from memory.extractor import rule_extract


def _extract(text: str):
    return rule_extract([{"role": "user", "content": text}], ["m1"])


def _has(items, *, category, key=None, value=None):
    for it in items:
        if it["category"] != category:
            continue
        if key is not None and it.get("key") != key:
            continue
        if value is not None and it["value"].lower() != value.lower():
            continue
        return True
    return False


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I work at Stripe.", [("employment", "current_company", "Stripe")]),
        ("I just joined Notion.", [("employment", "current_company", "Notion")]),
        (
            "I'm a Product Manager at Notion.",
            [
                ("employment", "current_company", "Notion"),
                ("employment", "current_role", "Product Manager"),
            ],
        ),
        (
            "I just joined Notion as a PM last week.",
            [
                ("employment", "current_company", "Notion"),
                ("employment", "current_role", "Product Manager"),
            ],
        ),
    ],
)
def test_employment_rules(text, expected):
    out = _extract(text)
    for cat, key, value in expected:
        assert _has(out, category=cat, key=key, value=value), f"{text!r} -> missing {cat}.{key}={value}; got {out}"


def test_location_move_with_pair():
    out = _extract("I just moved to Berlin from NYC last month.")
    assert _has(out, category="location", key="current_city", value="Berlin")
    assert _has(out, category="location", key="previous_city", value="NYC")


def test_location_live_in():
    out = _extract("I live in Berlin.")
    assert _has(out, category="location", key="current_city", value="Berlin")


def test_pet_with_name_and_species():
    out = _extract("I have a dog named Biscuit.")
    assert _has(out, category="pet", key="name", value="Biscuit")
    assert _has(out, category="pet", key="species", value="dog")


def test_pet_in_compound_sentence():
    out = _extract("I have a cat named Pixel and live in Lisbon.")
    assert _has(out, category="pet", key="name", value="Pixel")
    assert _has(out, category="location", key="current_city", value="Lisbon")


def test_dietary_vegetarian():
    out = _extract("I'm vegetarian.")
    assert _has(out, category="dietary", value="vegetarian")


def test_allergy_in_compound():
    out = _extract("I'm vegetarian and allergic to shellfish.")
    assert _has(out, category="dietary", value="vegetarian")
    assert _has(out, category="allergy", value="shellfish")


def test_allergy_multiple():
    out = _extract("I'm allergic to peanuts and dust.")
    assert _has(out, category="allergy", value="peanuts")
    assert _has(out, category="allergy", value="dust")


def test_preference_concise():
    out = _extract("I prefer concise answers — please don't pad.")
    assert _has(out, category="answer_style", value="concise")


def test_correction_role_at_company():
    out = _extract(
        "Side note — actually, I meant Notion as a Product Manager, not as a PM intern."
    )
    # The corrected belief is "Notion as Product Manager"
    assert _has(out, category="employment", key="current_company", value="Notion")
    assert _has(out, category="employment", key="current_role", value="Product Manager")
    # And we MUST NOT have emitted "intern" as a role
    assert not _has(out, category="employment", value="intern")


def test_assistant_messages_ignored():
    out = rule_extract(
        [
            {"role": "assistant", "content": "I work at Stripe."},
            {"role": "user", "content": "Cool."},
        ],
        ["m1", "m2"],
    )
    # Assistant message must NOT produce extracts.
    assert not _has(out, category="employment")


def test_negation_blocks_positive_allergy_extraction():
    """Pre-fix this returned allergy.peanuts because the negation regex
    required a specific verb after 'not' that didn't include 'allergic'."""
    out = _extract("I am not allergic to peanuts.")
    assert not _has(out, category="allergy")


def test_negation_blocks_positive_preference_extraction():
    """Pre-fix this returned answer_style.concise because 'do not prefer'
    wasn't recognised as negation."""
    out = _extract("I do not prefer concise answers.")
    assert not _has(out, category="answer_style")


def test_present_pivot_overrides_earlier_past_marker():
    """`I used to work at Stripe, now I work at Notion.` previously yielded
    employment.previous_company=Notion because past was checked across the
    whole text. Position-aware past detection puts Notion in the present."""
    out = _extract("I used to work at Stripe, now I work at Notion.")
    assert _has(out, category="employment", key="current_company", value="Notion")
    assert not _has(out, category="employment", key="previous_company", value="Notion")


def test_negation_does_not_break_positive_in_other_sentence():
    """Sanity: a negated sentence being dropped must not nuke a positive
    sentence in the same message."""
    out = _extract("I do not prefer long answers. I work at Notion.")
    assert _has(out, category="employment", key="current_company", value="Notion")
    assert not _has(out, category="answer_style")


def test_negation_is_clause_level_not_whole_sentence():
    """Pre-fix the whole sentence was dropped if any negation marker
    appeared. These three lost real positive facts. Post-fix, only the
    negated clause is dropped.
    """
    out = _extract("I do not eat meat because I am vegetarian.")
    assert _has(out, category="dietary", value="vegetarian")

    out = _extract("I can't eat shellfish because I am allergic to shellfish.")
    assert _has(out, category="allergy", value="shellfish")

    out = _extract("I do not have a dog, but I have a cat named Pixel.")
    assert _has(out, category="pet", key="name", value="Pixel")
    assert _has(out, category="pet", key="species", value="cat")


def test_pure_negation_still_drops_completely():
    """Sanity: a sentence whose every clause is negative still emits no
    memory."""
    assert _extract("I do not have a dog.") == []
    assert _extract("I am not allergic to peanuts.") == []
    assert _extract("I do not prefer concise answers.") == []


def test_dedup_within_turn():
    out = rule_extract(
        [
            {"role": "user", "content": "I work at Stripe."},
            {"role": "user", "content": "I work at Stripe."},
        ],
        ["m1", "m2"],
    )
    stripe_count = sum(
        1 for o in out if o["category"] == "employment" and o["value"].lower() == "stripe"
    )
    assert stripe_count == 1
