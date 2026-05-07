"""Robustness — malformed input must 4xx, never crash. Concurrent sessions must
not bleed. Unicode survives the round-trip.
"""

from __future__ import annotations


def test_malformed_json(client):
    r = client.post(
        "/turns",
        content=b"{not json",
        headers={"content-type": "application/json"},
    )
    assert r.status_code in (400, 422)


def test_missing_required_fields(client):
    r = client.post("/turns", json={"session_id": "s", "messages": []})
    assert r.status_code == 422


def test_empty_messages_array(client):
    r = client.post(
        "/turns",
        json={
            "session_id": "s",
            "user_id": "u",
            "messages": [],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 422


def test_role_outside_enum(client):
    r = client.post(
        "/turns",
        json={
            "session_id": "s",
            "user_id": "u",
            "messages": [{"role": "robot", "content": "hi"}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 422


def test_unicode_round_trips(client):
    text = "我住在北京 — café — 🐶 Biscuit"
    r = client.post(
        "/turns",
        json={
            "session_id": "uni",
            "user_id": "u-uni",
            "messages": [{"role": "user", "content": text}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 201
    r = client.post(
        "/search",
        json={"query": "Biscuit", "session_id": None, "user_id": "u-uni", "limit": 5},
    )
    assert r.status_code == 200
    contents = [it["content"] for it in r.json()["results"]]
    assert any("Biscuit" in c for c in contents)


def test_concurrent_sessions_do_not_bleed(client):
    # Two users, two sessions, same content keyword.
    client.post(
        "/turns",
        json={
            "session_id": "s-A",
            "user_id": "user-A",
            "messages": [{"role": "user", "content": "I work at Stripe."}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    client.post(
        "/turns",
        json={
            "session_id": "s-B",
            "user_id": "user-B",
            "messages": [{"role": "user", "content": "I work at Notion."}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    a = client.post(
        "/recall",
        json={"query": "where does the user work?", "session_id": "any", "user_id": "user-A", "max_tokens": 256},
    ).json()
    b = client.post(
        "/recall",
        json={"query": "where does the user work?", "session_id": "any", "user_id": "user-B", "max_tokens": 256},
    ).json()
    assert "Stripe" in a["context"] and "Notion" not in a["context"]
    assert "Notion" in b["context"] and "Stripe" not in b["context"]


def test_oversized_payload_413(client):
    huge = "x" * 250_000
    r = client.post(
        "/turns",
        json={
            "session_id": "s",
            "user_id": "u",
            "messages": [{"role": "user", "content": huge}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    assert r.status_code == 413
