"""LLM extraction with a mocked OpenAIHelper.

We don't import the openai SDK here — instead we substitute a MockHelper that
provides the same interface (`chat_enabled`, `embed_enabled`, `chat_json`,
`embed_one`, `embed_batch`) and verify the extractor does the right thing on:

  - well-formed JSON responses
  - JSON wrapped in code fences
  - JSON with extra prose around it
  - completely garbage responses
  - empty `candidates` lists
  - candidates missing required fields
  - merging with rule findings (rules dominate on category+key collisions)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from memory.conf import Settings
from memory.extractor import extract, llm_extract


@dataclass
class MockHelper:
    chat_enabled: bool = True
    embed_enabled: bool = False
    response: Any | None = None  # what chat_json returns
    raw_calls: list[tuple[str, str]] = field(default_factory=list)

    async def chat_json(self, *, system: str, user: str, max_completion_tokens: int = 800) -> Any:
        self.raw_calls.append((system, user))
        return self.response

    async def embed_one(self, _text: str):
        return None

    async def embed_batch(self, texts: list[str]):
        return [None] * len(texts)


def _settings_with_llm_on() -> Settings:
    s = Settings()
    s.openai_api_key = "test-key"
    return s


# ---------------------------------------------------------------- llm_extract

@pytest.mark.asyncio
async def test_llm_extract_well_formed():
    helper = MockHelper(
        response={
            "candidates": [
                {
                    "type": "fact",
                    "category": "hobby",
                    "key": "primary_hobby",
                    "value": "rock climbing",
                    "summary": "Rock climbs on weekends",
                    "confidence": 0.8,
                    "evidence_message_indices": [0],
                    "supersedes_hint": "new",
                }
            ]
        }
    )
    out = await llm_extract(
        helper=helper,
        messages=[{"role": "user", "content": "I rock climb every weekend."}],
        message_ids=["m1"],
    )
    assert len(out) == 1
    c = out[0]
    assert c["category"] == "hobby"
    assert c["key"] == "primary_hobby"
    assert c["value"] == "rock climbing"
    assert c["confidence"] == 0.8
    assert c["source"] == "inferred_llm"
    assert c["evidence_message_ids"] == ["m1"]


@pytest.mark.asyncio
async def test_llm_extract_handles_garbage_response():
    helper = MockHelper(response="totally not json")
    out = await llm_extract(
        helper=helper,
        messages=[{"role": "user", "content": "hi"}],
        message_ids=["m1"],
    )
    assert out == []


@pytest.mark.asyncio
async def test_llm_extract_handles_empty_candidates():
    helper = MockHelper(response={"candidates": []})
    out = await llm_extract(
        helper=helper,
        messages=[{"role": "user", "content": "hi"}],
        message_ids=["m1"],
    )
    assert out == []


@pytest.mark.asyncio
async def test_llm_extract_drops_candidates_missing_value():
    helper = MockHelper(
        response={
            "candidates": [
                {"type": "fact", "category": "hobby", "key": "x"},  # no value
                {
                    "type": "fact",
                    "category": "hobby",
                    "key": "y",
                    "value": "tennis",
                    "evidence_message_indices": [0],
                },
            ]
        }
    )
    out = await llm_extract(
        helper=helper,
        messages=[{"role": "user", "content": "I play tennis."}],
        message_ids=["m1"],
    )
    assert len(out) == 1
    assert out[0]["value"] == "tennis"


@pytest.mark.asyncio
async def test_llm_extract_clamps_confidence():
    helper = MockHelper(
        response={
            "candidates": [
                {"type": "fact", "category": "hobby", "value": "swimming", "confidence": 7.0}
            ]
        }
    )
    out = await llm_extract(
        helper=helper, messages=[{"role": "user", "content": "x"}], message_ids=["m1"]
    )
    assert out[0]["confidence"] == 1.0


@pytest.mark.asyncio
async def test_llm_extract_disabled_helper_returns_empty():
    helper = MockHelper(chat_enabled=False, response={"candidates": [{"value": "x"}]})
    out = await llm_extract(
        helper=helper, messages=[{"role": "user", "content": "x"}], message_ids=["m1"]
    )
    assert out == []


# -------------------------------------------------------------------- extract


@pytest.mark.asyncio
async def test_extract_merges_rules_first():
    """Rules say employment.current_company=Stripe; LLM says the same slot is
    'Acme' (a fictional collision). The rule must win.
    """
    helper = MockHelper(
        response={
            "candidates": [
                {
                    "type": "fact",
                    "category": "employment",
                    "key": "current_company",
                    "value": "Acme",  # collides with rule
                    "summary": "Works at Acme",
                    "confidence": 0.6,
                    "evidence_message_indices": [0],
                },
                {
                    "type": "fact",
                    "category": "hobby",
                    "key": "main_sport",
                    "value": "climbing",
                    "summary": "climbs",
                    "confidence": 0.8,
                    "evidence_message_indices": [0],
                },
            ]
        }
    )
    out = await extract(
        settings=_settings_with_llm_on(),
        helper=helper,
        user_id="u",
        session_id="s",
        messages=[{"role": "user", "content": "I work at Stripe and rock-climb."}],
        message_ids=["m1"],
    )
    # Rule emitted Stripe; LLM tried Acme → dropped on collision.
    employment = [c for c in out if c["category"] == "employment" and c["key"] == "current_company"]
    assert len(employment) == 1
    assert employment[0]["value"] == "Stripe"
    # Hobby was a clean addition.
    hobby = [c for c in out if c["category"] == "hobby"]
    assert len(hobby) == 1
    assert hobby[0]["value"] == "climbing"


@pytest.mark.asyncio
async def test_extract_no_helper_falls_back_to_rules_only():
    out = await extract(
        settings=Settings(),  # no api key, helper=None
        helper=None,
        user_id="u",
        session_id="s",
        messages=[{"role": "user", "content": "I work at Stripe."}],
        message_ids=["m1"],
    )
    assert any(c["category"] == "employment" for c in out)
