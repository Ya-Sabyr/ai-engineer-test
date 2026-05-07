"""Contract tests — every endpoint, exact shapes, status codes."""

from __future__ import annotations


def _turn(client, *, session_id="s1", user_id="u1", text="I live in Berlin."):
    return client.post(
        "/turns",
        json={
            "session_id": session_id,
            "user_id": user_id,
            "messages": [{"role": "user", "content": text}],
            "timestamp": "2025-03-15T10:30:00Z",
            "metadata": {},
        },
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_post_turns_201_and_id(client):
    r = _turn(client)
    assert r.status_code == 201, r.text
    body = r.json()
    assert isinstance(body["id"], str) and len(body["id"]) > 0


def test_recall_immediately_after_turn(client):
    """Synchronous correctness — after /turns 201, /recall must already see it.

    This contract test uses keyword overlap so it works on the v1 naive FTS recall.
    Higher-quality intent-matching ('Where does the user live?' → 'Berlin') is the
    job of v3+ scoring and is exercised by the recall-quality fixture.
    """
    _turn(client, text="I just moved to Berlin from NYC last month.")
    r = client.post(
        "/recall",
        json={"query": "Berlin move", "session_id": "s2", "user_id": "u1", "max_tokens": 256},
    )
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body
    assert "Berlin" in body["context"]
    for c in body["citations"]:
        assert {"turn_id", "score", "snippet"} <= set(c.keys())


def test_recall_cold_session_returns_empty(client):
    r = client.post(
        "/recall",
        json={
            "query": "anything at all",
            "session_id": "fresh-session",
            "user_id": "no-such-user",
            "max_tokens": 512,
        },
    )
    assert r.status_code == 200
    assert r.json() == {"context": "", "citations": []}


def test_search_shape(client):
    _turn(client, text="The dog Biscuit walks every morning.")
    r = client.post(
        "/search",
        json={"query": "Biscuit", "session_id": None, "user_id": "u1", "limit": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert "results" in body
    if body["results"]:
        item = body["results"][0]
        assert {"content", "score", "session_id", "timestamp", "metadata"} <= set(item.keys())


def test_users_memories_returns_structured_list(client):
    _turn(client)
    r = client.get("/users/u1/memories")
    assert r.status_code == 200
    body = r.json()
    assert "memories" in body and isinstance(body["memories"], list)


def test_delete_session(client):
    _turn(client, session_id="to-del")
    r = client.delete("/sessions/to-del")
    assert r.status_code == 204
    s = client.post(
        "/search", json={"query": "Berlin", "session_id": "to-del", "user_id": None, "limit": 10}
    )
    assert s.json()["results"] == []


def test_delete_user(client):
    _turn(client, user_id="bye")
    r = client.delete("/users/bye")
    assert r.status_code == 204
    m = client.get("/users/bye/memories")
    assert m.json() == {"memories": []}


def test_auth_token_enforced_when_set(client, with_auth_token):
    # Need to rebuild client because settings changed mid-fixture.
    from fastapi.testclient import TestClient

    from memory import app as app_module

    with TestClient(app_module.create_app()) as c:
        # health is public
        assert c.get("/health").status_code == 200
        # /turns without token → 401
        r = c.post(
            "/turns",
            json={
                "session_id": "s",
                "user_id": "u",
                "messages": [{"role": "user", "content": "hi"}],
                "timestamp": "2025-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        assert r.status_code == 401
        # with token → 201
        r = c.post(
            "/turns",
            headers={"Authorization": f"Bearer {with_auth_token}"},
            json={
                "session_id": "s",
                "user_id": "u",
                "messages": [{"role": "user", "content": "hi"}],
                "timestamp": "2025-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        assert r.status_code == 201
