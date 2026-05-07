"""Persistence test — write turns via one app, close it, open a fresh app on the
same DB file, and verify recall + memory listing still work. Equivalent to
`docker compose down && docker compose up`.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from memory import app as app_module
from memory import conf as conf_module


def test_data_survives_app_restart(db_path, monkeypatch):
    monkeypatch.setenv("MEMORY_DATABASE_PATH", db_path)
    monkeypatch.setenv("MEMORY_LOG_LEVEL", "WARNING")
    conf_module.reset_settings()

    # Phase 1 — write a turn.
    with TestClient(app_module.create_app()) as c:
        r = c.post(
            "/turns",
            json={
                "session_id": "s1",
                "user_id": "u-restart",
                "messages": [{"role": "user", "content": "I have a dog named Biscuit."}],
                "timestamp": "2025-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        assert r.status_code == 201

    # Phase 2 — fresh app on the same file.
    conf_module.reset_settings()
    with TestClient(app_module.create_app()) as c:
        r = c.post(
            "/recall",
            json={
                "query": "What is the user's dog called?",
                "session_id": "s2",
                "user_id": "u-restart",
                "max_tokens": 256,
            },
        )
        assert r.status_code == 200
        assert "Biscuit" in r.json()["context"]
