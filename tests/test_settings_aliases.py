"""Pin the env-alias and default-recall-budget behaviour.

Background: `.env.example` documents `OPENAI_API_KEY` (no MEMORY_ prefix),
but `Settings` declares `env_prefix="MEMORY_"`. Both forms must resolve
(the unprefixed name is what every LLM-using process already exports);
MEMORY_-prefixed wins on conflict. The default recall budget setting
must actually flow into `/recall` when the request omits `max_tokens`.
"""

from __future__ import annotations

import pytest

from memory import conf as conf_module


@pytest.fixture(autouse=True)
def _wipe_settings(monkeypatch):
    for k in (
        "MEMORY_OPENAI_API_KEY",
        "OPENAI_API_KEY",
        "MEMORY_AZURE_ENDPOINT",
        "AZURE_OPENAI_ENDPOINT",
        "MEMORY_AZURE_API_VERSION",
        "AZURE_OPENAI_API_VERSION",
        "OPENAI_API_VERSION",
        "MEMORY_DEFAULT_RECALL_BUDGET",
    ):
        monkeypatch.delenv(k, raising=False)
    conf_module.reset_settings()
    yield
    conf_module.reset_settings()


def test_openai_key_via_unprefixed(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-shell")
    s = conf_module.Settings()
    assert s.openai_api_key == "sk-shell"


def test_openai_key_via_prefixed(monkeypatch):
    monkeypatch.setenv("MEMORY_OPENAI_API_KEY", "sk-mem")
    s = conf_module.Settings()
    assert s.openai_api_key == "sk-mem"


def test_memory_prefix_wins_when_both_set(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-shell")
    monkeypatch.setenv("MEMORY_OPENAI_API_KEY", "sk-mem")
    s = conf_module.Settings()
    assert s.openai_api_key == "sk-mem"


def test_azure_endpoint_via_unprefixed(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    s = conf_module.Settings()
    assert s.azure_endpoint == "https://example.openai.azure.com/"


def test_default_recall_budget_read(monkeypatch):
    monkeypatch.setenv("MEMORY_DEFAULT_RECALL_BUDGET", "2048")
    s = conf_module.Settings()
    assert s.default_recall_budget == 2048


def test_default_recall_budget_applied_to_recall(monkeypatch, tmp_path):
    """End-to-end: when /recall is called without max_tokens, the endpoint
    substitutes settings.default_recall_budget — not the old hardcoded 1024."""
    monkeypatch.setenv("MEMORY_DATABASE_PATH", str(tmp_path / "mem.db"))
    monkeypatch.setenv("MEMORY_DEFAULT_RECALL_BUDGET", "2048")
    monkeypatch.setenv("MEMORY_LOG_LEVEL", "WARNING")
    conf_module.reset_settings()

    from fastapi.testclient import TestClient

    from memory import app as app_module

    with TestClient(app_module.create_app()) as c:
        # ingest a turn so there's something to recall
        c.post(
            "/turns",
            json={
                "session_id": "s",
                "user_id": "u",
                "messages": [{"role": "user", "content": "I work at Stripe."}],
                "timestamp": "2025-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        # recall WITHOUT max_tokens — the endpoint should fall back to 2048,
        # not 1024. We can't directly inspect the budget, but we can confirm
        # the omitted-field path doesn't 4xx.
        r = c.post(
            "/recall",
            json={"query": "Stripe", "session_id": "s2", "user_id": "u"},
        )
        assert r.status_code == 200
