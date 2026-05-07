"""End-to-end supersession tests against the FastAPI app — write turns through
/turns, then inspect /users/{id}/memories for the active/superseded chain and
confirm /recall surfaces the current value with history visible when asked.
"""

from __future__ import annotations


def _post_turn(client, *, user_id, session_id, content, ts="2025-03-15T10:30:00Z"):
    return client.post(
        "/turns",
        json={
            "session_id": session_id,
            "user_id": user_id,
            "messages": [{"role": "user", "content": content}],
            "timestamp": ts,
            "metadata": {},
        },
    )


def test_employment_change_chains(client):
    _post_turn(client, user_id="u-emp", session_id="s1", content="I work at Stripe.")
    _post_turn(client, user_id="u-emp", session_id="s2", content="I just joined Notion as a PM.")

    mems = client.get("/users/u-emp/memories").json()["memories"]

    # Find current_company entries.
    company_mems = [m for m in mems if m["key"] == "current_company"]
    assert len(company_mems) == 2, mems

    by_active = {m["active"]: m for m in company_mems}
    assert by_active[True]["value"] == "Notion"
    assert by_active[False]["value"] == "Stripe"
    # The new (active) memory points back at the old one.
    assert by_active[True]["supersedes"] == by_active[False]["id"]


def test_location_change_chains(client):
    _post_turn(client, user_id="u-loc", session_id="s1", content="I live in NYC.")
    _post_turn(client, user_id="u-loc", session_id="s2", content="I moved to Berlin.")

    mems = client.get("/users/u-loc/memories").json()["memories"]
    cities = [m for m in mems if m["key"] == "current_city"]
    assert len(cities) == 2

    by_active = {m["active"]: m for m in cities}
    assert by_active[True]["value"] == "Berlin"
    assert by_active[False]["value"] == "NYC"


def test_recall_returns_current_not_stale(client):
    _post_turn(client, user_id="u-rec", session_id="s1", content="I work at Stripe.")
    _post_turn(client, user_id="u-rec", session_id="s2", content="I just joined Notion.")

    body = client.post(
        "/recall",
        json={
            "query": "Where does the user work?",
            "session_id": "fresh",
            "user_id": "u-rec",
            "max_tokens": 512,
        },
    ).json()
    assert "Notion" in body["context"]
    # The active fact dominates — Stripe shouldn't be presented as the current truth.
    assert "Currently works at Stripe" not in body["context"]


def test_recall_history_block_on_temporal_query(client):
    _post_turn(client, user_id="u-his", session_id="s1", content="I work at Stripe.")
    _post_turn(client, user_id="u-his", session_id="s2", content="I just joined Notion.")

    body = client.post(
        "/recall",
        json={
            "query": "Where did the user previously work?",
            "session_id": "fresh",
            "user_id": "u-his",
            "max_tokens": 512,
        },
    ).json()
    assert "Notion" in body["context"]
    assert "Stripe" in body["context"]
    assert "## Past facts" in body["context"]


def test_correction_filters_corrected_term(client):
    _post_turn(
        client,
        user_id="u-corr",
        session_id="s1",
        content="I just joined Notion.",
    )
    _post_turn(
        client,
        user_id="u-corr",
        session_id="s1",
        content="Actually, I meant Notion as a Product Manager, not as a PM intern.",
    )

    body = client.post(
        "/recall",
        json={
            "query": "What is the user's exact role at Notion?",
            "session_id": "fresh",
            "user_id": "u-corr",
            "max_tokens": 512,
        },
    ).json()
    assert "Product Manager" in body["context"]
    # The active belief must not present "intern" as a current role.
    assert "PM intern" not in body["context"]
    assert "intern" not in body["context"].lower()
