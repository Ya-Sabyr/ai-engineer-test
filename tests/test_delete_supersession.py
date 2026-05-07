"""DELETE /sessions used to break the supersession chain.

  - Deleting the OLD session containing the superseded ancestor failed with
    FOREIGN KEY constraint (the newer memory's `supersedes` column pointed
    at it).
  - Deleting the NEW session left the older row marked inactive — so the
    user had no current fact at all.

The post-fix contract is:

  - Schema: `supersedes` becomes ON DELETE SET NULL.
  - `delete_session` / `delete_user` walk forward through the chain: any
    memory whose ancestor is being removed has its `supersedes` set to
    NULL, and any active row whose successor is being removed gets
    re-promoted (active=1) so the user always has a current fact.
"""

from __future__ import annotations


def _post_turn(client, *, user_id, session_id, content, ts="2025-01-01T00:00:00Z"):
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


def test_delete_old_session_does_not_violate_fk(client):
    _post_turn(client, user_id="u", session_id="old", content="I work at Stripe.")
    _post_turn(client, user_id="u", session_id="new", content="I just joined Notion.")

    # Pre: the new memory points at the old via `supersedes`.
    pre = client.get("/users/u/memories").json()["memories"]
    new = next(m for m in pre if m["value"] == "Notion")
    assert new["supersedes"] is not None

    # Deleting the old session must succeed even though the FK target is gone.
    r = client.delete("/sessions/old")
    assert r.status_code == 204

    post = client.get("/users/u/memories").json()["memories"]
    survivors = [m for m in post if m["value"] in ("Stripe", "Notion")]
    # Notion remains active; Stripe is gone.
    assert any(m["value"] == "Notion" and m["active"] for m in survivors)
    assert not any(m["value"] == "Stripe" for m in survivors)
    # Notion's `supersedes` is now NULL (the row it pointed to is gone).
    notion = next(m for m in post if m["value"] == "Notion")
    assert notion["supersedes"] is None


def test_delete_new_session_promotes_older_back_to_active(client):
    _post_turn(client, user_id="u2", session_id="old", content="I work at Stripe.")
    _post_turn(client, user_id="u2", session_id="new", content="I just joined Notion.")

    r = client.delete("/sessions/new")
    assert r.status_code == 204

    post = client.get("/users/u2/memories").json()["memories"]
    # The newer Notion row is gone; the older Stripe row gets re-promoted to
    # active so the user is not left with zero current facts.
    assert not any(m["value"] == "Notion" for m in post)
    stripe = next(m for m in post if m["value"] == "Stripe")
    assert stripe["active"], "older memory must be re-promoted to active when its successor is deleted"


def test_delete_middle_link_relinks_chain(client):
    """A → B → C, then delete B. C must keep pointing back at A so a
    later delete-C can promote A. The pre-fix behaviour was NULL-out,
    which lost the chain and left A inactive forever after delete-C.
    """
    _post_turn(client, user_id="u-mid", session_id="sA", content="I work at Acme")
    _post_turn(client, user_id="u-mid", session_id="sB", content="I just joined Boost")
    _post_turn(client, user_id="u-mid", session_id="sC", content="I just joined Catalyst")

    # Delete the middle link.
    assert client.delete("/sessions/sB").status_code == 204

    after_b = client.get("/users/u-mid/memories").json()["memories"]
    a_row = next(m for m in after_b if m["value"] == "Acme")
    c_row = next(m for m in after_b if m["value"] == "Catalyst")
    # Active row C must now point back at A (relink), not NULL (orphan).
    assert c_row["active"] is True
    assert c_row["supersedes"] == a_row["id"], (
        "deleting middle link must relink C → A, not orphan C"
    )
    assert a_row["active"] is False

    # Now delete C; A must come back to active.
    assert client.delete("/sessions/sC").status_code == 204
    after_c = client.get("/users/u-mid/memories").json()["memories"]
    survivors = [m for m in after_c if m["value"] == "Acme"]
    assert len(survivors) == 1
    assert survivors[0]["active"] is True, "A must be promoted active when C is deleted"


def test_delete_user_walks_full_chain(client):
    """Three jobs in a row → delete the user → everything goes away cleanly."""
    _post_turn(client, user_id="u3", session_id="s1", content="I work at Acme")
    _post_turn(client, user_id="u3", session_id="s2", content="I just joined Boost")
    _post_turn(client, user_id="u3", session_id="s3", content="I just joined Catalyst")

    r = client.delete("/users/u3")
    assert r.status_code == 204
    assert client.get("/users/u3/memories").json() == {"memories": []}
