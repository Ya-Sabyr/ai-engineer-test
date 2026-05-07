"""Pin the consolidated low-signal predicate.

Pre-fix the extractor and recall had drifted copies. Specifically the
extractor caught "Someday I want to move to Paris" but the recall predicate
did not — so the raw text could leak via FTS even after extraction
correctly refused to make a memory of it.
"""

from __future__ import annotations

import pytest

from memory.extractor import is_low_signal_for_recall, rule_extract


@pytest.mark.parametrize(
    "text",
    [
        "if I had a dog I would name it Pepperoni",
        "I'd buy a place in Lisbon if I could afford it",
        "Someday I want to move to Paris",
        "hypothetically I'd live in a treehouse",
        "fictional thought experiment: I work at NASA",
        "I do not have a dog",
        "I don't own a car",
        "My friend Sarah just got a job at Stripe",
        "actually I meant Notion as a Product Manager",
    ],
)
def test_low_signal_text_filtered(text: str):
    assert is_low_signal_for_recall(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "I work at Stripe.",
        "I live in Berlin.",
        "I have a dog named Biscuit.",
        "I'm vegetarian.",
        "I prefer concise answers.",
    ],
)
def test_high_signal_text_kept(text: str):
    assert is_low_signal_for_recall(text) is False


def test_extractor_and_recall_agree_on_someday():
    """The specific drift case from the review: \"Someday I want to move to
    Paris\" must be empty from both sides — extractor refuses it AND recall
    refuses to surface it as raw text."""
    text = "Someday I want to move to Paris."
    # extractor refuses to make memory of this
    cands = rule_extract([{"role": "user", "content": text}], ["m1"])
    assert cands == []
    # ...and recall would refuse to surface the raw text too
    assert is_low_signal_for_recall(text) is True
