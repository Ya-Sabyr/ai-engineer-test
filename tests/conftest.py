"""Test fixtures.

Each test gets a fresh on-disk SQLite file (via tmp_path) so persistence tests
can close+reopen the store without interfering with other tests. The FastAPI app
is built per-test by overriding the database_path setting.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from memory import app as app_module
from memory import conf as conf_module


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "memory.db")


@pytest.fixture
def settings(monkeypatch, db_path):
    # Wipe any env that pydantic-settings might pick up so tests are deterministic.
    for k in list(os.environ):
        if k.startswith("MEMORY_"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MEMORY_DATABASE_PATH", db_path)
    monkeypatch.setenv("MEMORY_LOG_LEVEL", "WARNING")
    conf_module.reset_settings()
    yield conf_module.get_settings()
    conf_module.reset_settings()


@pytest.fixture
def client(settings):
    app = app_module.create_app()
    with TestClient(app) as c:
        yield c


@pytest.fixture
def with_auth_token(monkeypatch, settings):
    monkeypatch.setenv("MEMORY_AUTH_TOKEN", "secret-token")
    conf_module.reset_settings()
    return "secret-token"
