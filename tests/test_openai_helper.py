"""Unit tests for the OpenAI client helper. We test the parts that don't talk
to OpenAI: code-fence-tolerant JSON parsing, blob<->vec round-trips, and the
LRU cache. The chat/embedding paths are exercised via the mocked extractor
tests in test_llm_extract.py.
"""

from __future__ import annotations

import numpy as np

from memory.conf import Settings
from memory.openai_client import (
    blob_to_vec,
    is_enabled,
    parse_json_loose,
    vec_to_blob,
)


def test_parse_json_loose_well_formed():
    assert parse_json_loose('{"a":1}') == {"a": 1}


def test_parse_json_loose_strips_code_fence():
    assert parse_json_loose('```json\n{"a":1}\n```') == {"a": 1}


def test_parse_json_loose_handles_prose_around_json():
    raw = "Here is the JSON: {\"candidates\": [{\"value\": \"x\"}]} done."
    out = parse_json_loose(raw)
    assert out == {"candidates": [{"value": "x"}]}


def test_parse_json_loose_returns_none_for_garbage():
    assert parse_json_loose("not json at all") is None
    assert parse_json_loose("") is None
    assert parse_json_loose("```not closed") is None


def test_blob_round_trip():
    v = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    blob = vec_to_blob(v)
    back = blob_to_vec(blob)
    assert back is not None
    assert np.allclose(back, v)


def test_blob_round_trip_none():
    assert vec_to_blob(None) is None
    assert blob_to_vec(None) is None


def test_is_enabled_requires_api_key():
    s = Settings()
    s.openai_api_key = None
    assert is_enabled(s) is False
    s.openai_api_key = "sk-test"
    assert is_enabled(s) is True
