"""Regression pins for the second-pass review fixes (v10).

Each test names the bug it pins so the next review knows what these guard.
"""

from __future__ import annotations

import threading


def _post_turn(client, **kw):
    body = {
        "session_id": kw["session_id"],
        "user_id": kw.get("user_id"),
        "messages": kw["messages"],
        "timestamp": kw.get("timestamp", "2025-01-01T00:00:00Z"),
        "metadata": kw.get("metadata", {}),
    }
    return client.post("/turns", json=body)


# ---------- /search must require at least one scope ----------------------

def test_search_requires_at_least_one_scope(client):
    """Pre-fix: POST /search with both user_id and session_id null
    matched every message in the store, leaking across users. Post-fix:
    returns []."""
    # Seed two users so we'd notice cross-tenant leakage.
    _post_turn(
        client,
        session_id="sA",
        user_id="alice",
        messages=[{"role": "user", "content": "Alice loves Stripe."}],
    )
    _post_turn(
        client,
        session_id="sB",
        user_id="bob",
        messages=[{"role": "user", "content": "Bob loves Notion."}],
    )

    # Both scopes null → must be empty.
    r = client.post(
        "/search",
        json={"query": "loves", "session_id": None, "user_id": None, "limit": 50},
    )
    assert r.status_code == 200
    assert r.json() == {"results": []}, r.json()

    # Scoped to alice → only alice's content.
    r = client.post(
        "/search",
        json={"query": "loves", "session_id": None, "user_id": "alice", "limit": 50},
    )
    contents = [it["content"] for it in r.json()["results"]]
    assert any("Alice" in c for c in contents)
    assert not any("Bob" in c for c in contents)


# ---------- timestamp validation ------------------------------------------

def test_iso_timestamp_required(client):
    """Pre-fix: any string was accepted. Post-fix: garbage → 422."""
    r = _post_turn(
        client,
        session_id="s",
        user_id="u",
        messages=[{"role": "user", "content": "hi"}],
        timestamp="not-a-date",
    )
    assert r.status_code == 422

    r = _post_turn(
        client,
        session_id="s",
        user_id="u",
        messages=[{"role": "user", "content": "hi"}],
        timestamp="2025-01-01T00:00:00Z",
    )
    assert r.status_code == 201


# ---------- /users/{id}/memories — full inspection fields -----------------

def test_memories_endpoint_exposes_category_summary_source(client):
    _post_turn(
        client,
        session_id="s",
        user_id="u-insp",
        messages=[{"role": "user", "content": "I work at Notion."}],
    )
    body = client.get("/users/u-insp/memories").json()
    assert body["memories"], "should have at least one extracted memory"
    m = body["memories"][0]
    for k in ("id", "type", "category", "key", "value", "summary",
              "confidence", "source", "source_session", "source_turn",
              "created_at", "updated_at", "supersedes", "active"):
        assert k in m, f"missing {k} in memory inspection payload: {m}"
    assert m["category"]
    assert m["source"] in {"user_explicit", "inferred_rule", "inferred_llm"}


# ---------- snippet uses turn timestamp, not ingestion --------------------

def test_recall_snippet_uses_turn_timestamp(client):
    """Pre-fix: snippet brackets showed the row's `created_at` (today).
    Post-fix: they show the user-supplied turn timestamp."""
    _post_turn(
        client,
        session_id="s",
        user_id="u-ts",
        messages=[{"role": "user", "content": "I just demoed Pegasus today."}],
        timestamp="2024-06-15T14:00:00Z",
    )
    body = client.post(
        "/recall",
        json={
            "query": "Pegasus demo",
            "session_id": "fresh",
            "user_id": "u-ts",
            "max_tokens": 512,
        },
    ).json()
    assert "[2024-06-15]" in body["context"], (
        f"expected turn timestamp [2024-06-15] in context, got: {body['context']!r}"
    )


# ---------- open-ended queries surface memories ---------------------------

def test_open_ended_recall_phrases_surface_memories(client):
    _post_turn(
        client,
        session_id="s",
        user_id="u-open",
        messages=[{"role": "user", "content": "I work at Notion and live in Berlin."}],
    )
    for q in [
        "Tell me everything about this user.",
        "What do we remember about this user?",
        "Give me the user profile.",
        "Tell me about this user.",
    ]:
        body = client.post(
            "/recall",
            json={"query": q, "session_id": "fresh", "user_id": "u-open", "max_tokens": 512},
        ).json()
        assert "Notion" in body["context"] or "Berlin" in body["context"], (
            f"open-query {q!r} returned empty: {body!r}"
        )


# ---------- anonymous (user_id=None) memories scope by session ------------

def test_anonymous_memories_do_not_collide_across_sessions(client):
    # Same content, two different anonymous sessions. Post-fix, each
    # session gets its OWN memory and the two don't supersede each other.
    _post_turn(
        client,
        session_id="anon-1",
        user_id=None,
        messages=[{"role": "user", "content": "I work at Stripe."}],
    )
    _post_turn(
        client,
        session_id="anon-2",
        user_id=None,
        messages=[{"role": "user", "content": "I work at Notion."}],
    )

    a = client.post(
        "/recall",
        json={"query": "Where does the user work?", "session_id": "anon-1", "user_id": None, "max_tokens": 512},
    ).json()
    b = client.post(
        "/recall",
        json={"query": "Where does the user work?", "session_id": "anon-2", "user_id": None, "max_tokens": 512},
    ).json()
    assert "Stripe" in a["context"] and "Notion" not in a["context"], a
    assert "Notion" in b["context"] and "Stripe" not in b["context"], b


# ---------- embedding writes serialise through the tx lock ---------------

def test_concurrent_writes_with_embeddings_serialize(monkeypatch, db_path):
    """The earlier "concurrent /turns" pin doesn't actually exercise the
    embedding code path — without an API key, app.py:post_turns skips it.
    This test explicitly enables the embedding path with a mocked helper
    so 20 concurrent /turns each call set_message_embedding /
    set_memory_embedding under load. Pre-fix the bare commit() inside
    those helpers would close a sibling _tx() and produce
    OperationalError; post-fix, all 20 succeed.
    """

    import numpy as np
    from fastapi.testclient import TestClient

    from memory import app as app_module
    from memory import conf as conf_module
    from memory.openai_client import OpenAIHelper

    monkeypatch.setenv("MEMORY_DATABASE_PATH", db_path)
    monkeypatch.setenv("MEMORY_LOG_LEVEL", "WARNING")
    conf_module.reset_settings()

    # Enable the embedding code path without making real API calls.
    async def fake_embed_batch(self, texts):
        # Tiny float32 vector per text — gets persisted via
        # set_message_embedding / set_memory_embedding under the write
        # lock. The interleaving we want to stress is many concurrent
        # /turns each writing several embeddings inside their own tx.
        return [np.asarray([0.1, 0.2, 0.3], dtype=np.float32) for _ in texts]

    async def fake_chat_json(self, *, system, user, max_completion_tokens=2000):
        return {"candidates": []}

    monkeypatch.setattr(OpenAIHelper, "embed_batch", fake_embed_batch)
    monkeypatch.setattr(OpenAIHelper, "chat_json", fake_chat_json)
    # Fake the gates that normally require an API key.
    monkeypatch.setattr(
        OpenAIHelper, "embed_enabled", property(lambda self: True),
    )
    monkeypatch.setattr(
        OpenAIHelper, "chat_enabled", property(lambda self: True),
    )

    statuses: list[int] = []
    lock = threading.Lock()

    with TestClient(app_module.create_app()) as c:

        def post(i: int):
            r = c.post(
                "/turns",
                json={
                    "session_id": f"emb-{i}",
                    "user_id": "u-emb",
                    "messages": [
                        {"role": "user", "content": f"I work at Acme {i} and live in Berlin {i}."}
                    ],
                    "timestamp": "2025-01-01T00:00:00Z",
                    "metadata": {},
                },
            )
            with lock:
                statuses.append(r.status_code)

        threads = [threading.Thread(target=post, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert all(s == 201 for s in statuses), statuses
        # Sanity: structured memories were extracted and the embedding
        # path actually fired — verify at the SQLite level that some
        # rows have a non-null `embedding` blob, which only happens via
        # set_message_embedding / set_memory_embedding.
        import sqlite3

        con = sqlite3.connect(db_path)
        try:
            with_msg_embed = con.execute(
                "SELECT COUNT(*) FROM messages WHERE embedding IS NOT NULL"
            ).fetchone()[0]
            with_mem_embed = con.execute(
                "SELECT COUNT(*) FROM memories WHERE embedding IS NOT NULL"
            ).fetchone()[0]
        finally:
            con.close()
        assert with_msg_embed >= 20, f"expected ≥20 message embeddings, got {with_msg_embed}"
        assert with_mem_embed > 0, f"expected some memory embeddings, got {with_mem_embed}"
