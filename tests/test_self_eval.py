"""Inline self-eval — runs the same fixture-driven probe set that
`make eval` runs, but against an in-process FastAPI TestClient. This
makes the brief's "ship a recall-quality fixture and report a metric"
requirement part of `make test` rather than a separate runtime step.

Two test modes:

  - rules-only — runs without an API key, asserts the easy fixture
    scores 100% and the hard fixture clears the documented floor.
  - LLM-on (parametrised but skipped unless OPENAI_API_KEY or the
    Azure variants are set) — runs with the real model, asserts the
    same fixtures clear stricter thresholds. Skipped in CI by default.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from memory import app as app_module
from memory import conf as conf_module

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


def _load_fixture(conv: str, probes: str) -> tuple[list[dict], list[dict]]:
    convs = []
    for line in (FIXTURES / conv).read_text(encoding="utf-8").splitlines():
        if line.strip():
            convs.append(json.loads(line))
    plist = json.loads((FIXTURES / probes).read_text(encoding="utf-8"))["probes"]
    return convs, plist


def _ingest(client: TestClient, convs: list[dict]) -> None:
    for c in convs:
        body = {
            "session_id": c["session_id"],
            "user_id": c.get("user_id"),
            "messages": c["messages"],
            "timestamp": c["timestamp"],
            "metadata": c.get("metadata", {}),
        }
        r = client.post("/turns", json=body)
        assert r.status_code == 201, r.text


def _score(probe: dict, recall_body: dict) -> float:
    ctx = recall_body.get("context", "") or ""
    expected = probe.get("expected_keywords", []) or []
    forbidden = probe.get("forbidden_keywords", []) or []
    expected_empty = probe.get("expected_empty", False)

    if expected_empty:
        return 1.0 if ctx.strip() == "" else 0.0

    if probe.get("axis") == "budget-respected":
        approx = max(1, len(ctx) // 4)
        return 1.0 if approx <= probe["max_tokens"] * 2 else 0.0

    missing = [k for k in expected if k.lower() not in ctx.lower()]
    leaked = [k for k in forbidden if k.lower() in ctx.lower()]
    if not missing and not leaked:
        return 1.0
    return 0.5 if (not missing and leaked) or (missing and not leaked) else 0.0


def _run_eval(client: TestClient, conv_file: str, probes_file: str) -> tuple[float, list[dict]]:
    convs, probes = _load_fixture(conv_file, probes_file)
    # Clear any state from prior probes for the users we'll touch.
    for uid in {c.get("user_id") for c in convs if c.get("user_id")}:
        client.delete(f"/users/{uid}")

    _ingest(client, convs)

    results: list[dict] = []
    for p in probes:
        body = {
            "query": p["query"],
            "session_id": p["session_id"],
            "user_id": p["user_id"],
            "max_tokens": p["max_tokens"],
        }
        r = client.post("/recall", json=body)
        assert r.status_code == 200, r.text
        results.append({
            "id": p["id"],
            "axis": p.get("axis", "other"),
            "score": _score(p, r.json()),
        })
    overall = sum(r["score"] for r in results) / max(1, len(results))
    return overall, results


@pytest.fixture
def rules_only_client(monkeypatch, tmp_path):
    """Force rules-only by clearing every LLM env var. The TestClient runs
    the full FastAPI app but with helper.chat_enabled / embed_enabled
    both False — rule extractor + FTS recall.
    """
    for k in (
        "OPENAI_API_KEY", "MEMORY_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT", "MEMORY_AZURE_ENDPOINT",
        "AZURE_OPENAI_API_VERSION", "MEMORY_AZURE_API_VERSION",
        "OPENAI_API_VERSION",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MEMORY_DATABASE_PATH", str(tmp_path / "eval.db"))
    monkeypatch.setenv("MEMORY_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", "")
    conf_module.reset_settings()

    with TestClient(app_module.create_app()) as c:
        yield c
    conf_module.reset_settings()


def test_easy_fixture_rules_only(rules_only_client):
    """The easy fixture is hand-picked; rules+recall should hit 100%.
    A regression below this threshold means a contract / scoring change
    just broke probes the system has always handled.
    """
    overall, results = _run_eval(
        rules_only_client, "conversations.jsonl", "recall_probes.json"
    )
    failed = [r for r in results if r["score"] < 1.0]
    assert overall >= 1.0, (
        f"easy fixture regressed: overall={overall:.2%}, failures={failed}"
    )


def test_hard_fixture_rules_only_above_floor(rules_only_client):
    """The hard fixture is designed to surface what only the LLM can
    capture. Rules-only should clear a documented floor — we set it
    just below the current 75% so a real regression trips it.
    """
    overall, results = _run_eval(
        rules_only_client, "conversations_hard.jsonl", "recall_probes_hard.json"
    )
    floor = 0.70
    failed = [r for r in results if r["score"] < 1.0]
    assert overall >= floor, (
        f"hard rules-only fell below {floor:.0%}: overall={overall:.2%}, "
        f"failures={failed}"
    )


def _has_llm_creds() -> bool:
    return bool(
        os.environ.get("MEMORY_OPENAI_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
    )


@pytest.mark.skipif(
    not _has_llm_creds(),
    reason="no OpenAI/Azure creds set — LLM eval skipped",
)
def test_hard_fixture_llm_on_above_floor(monkeypatch, tmp_path):
    """When creds ARE set (CI with secrets, or developer running locally),
    LLM-on should clear the higher floor. Default-skip in unit-test runs
    so `make test` is creds-free and fast.
    """
    monkeypatch.setenv("MEMORY_DATABASE_PATH", str(tmp_path / "eval_llm.db"))
    monkeypatch.setenv("MEMORY_LOG_LEVEL", "WARNING")
    # Embeddings off unless explicitly enabled — Azure resource may not
    # have a deployment. Caller can flip MEMORY_EMBEDDING_MODEL on.
    monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", os.environ.get("MEMORY_EMBEDDING_MODEL", ""))
    conf_module.reset_settings()
    with TestClient(app_module.create_app()) as c:
        overall, results = _run_eval(
            c, "conversations_hard.jsonl", "recall_probes_hard.json"
        )
    floor = 0.85
    failed = [r for r in results if r["score"] < 1.0]
    assert overall >= floor, (
        f"hard LLM-on fell below {floor:.0%}: overall={overall:.2%}, "
        f"failures={failed}"
    )
    conf_module.reset_settings()
