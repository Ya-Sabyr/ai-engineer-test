"""Self-eval harness — ingest fixtures, probe the running service, score.

Run against an already-running service:

    BASE_URL=http://localhost:8080 python fixtures/eval.py

Or via the Makefile (`make eval` requires the service to be up via `make run`
or `make docker-up`).

The script:
  1. Cleans every fixture user via DELETE /users/{user_id}.
  2. Replays fixtures/conversations.jsonl via POST /turns.
  3. Runs each probe in fixtures/recall_probes.json against /recall and
     /users/{user_id}/memories.
  4. Scores per axis and overall, prints a table, and writes the result to
     fixtures/eval.last.json so CHANGELOG entries can quote deltas.

A probe scores 1.0 when:
  - For non-empty probes: every expected_keyword appears in `context` and no
    forbidden_keyword appears.
  - For probes with `expected_empty=true`: `context == ""`.

Multi-hop probes also require all expected_keywords in context. Budget probes
just check that returned tokens (approximated as char_count // 4) ≤ max_tokens × 2.
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).parent
# Fixture paths can be overridden via env so the same script runs the easy and
# the hard fixtures (or any other set):
#   EVAL_CONVERSATIONS=fixtures/conversations_hard.jsonl \
#   EVAL_PROBES=fixtures/recall_probes_hard.json \
#   make eval
CONVERSATIONS = Path(
    os.environ.get("EVAL_CONVERSATIONS")
    or (ROOT / "conversations.jsonl")
)
PROBES = Path(
    os.environ.get("EVAL_PROBES")
    or (ROOT / "recall_probes.json")
)
LAST = Path(
    os.environ.get("EVAL_LAST")
    or (ROOT / "eval.last.json")
)

BASE_URL = os.environ.get("BASE_URL", "http://localhost:8080")
AUTH = os.environ.get("MEMORY_AUTH_TOKEN", "")
HEADERS = {"Authorization": f"Bearer {AUTH}"} if AUTH else {}


def _approx_tokens(s: str) -> int:
    return max(1, len(s) // 4)


def _all_user_ids() -> set[str]:
    users: set[str] = set()
    for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("user_id"):
            users.add(rec["user_id"])
    return users


def reset(client: httpx.Client) -> None:
    for uid in _all_user_ids():
        r = client.delete(f"/users/{uid}", headers=HEADERS)
        if r.status_code not in (204, 404):
            print(f"  ! reset for user={uid} → {r.status_code} {r.text[:100]}")


def ingest(client: httpx.Client) -> None:
    n = 0
    for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        body = {
            "session_id": rec["session_id"],
            "user_id": rec.get("user_id"),
            "messages": rec["messages"],
            "timestamp": rec["timestamp"],
            "metadata": rec.get("metadata", {}),
        }
        r = client.post("/turns", json=body, headers=HEADERS)
        r.raise_for_status()
        n += 1
    print(f"  ingested {n} turns")


def score_probe(probe: dict, recall_body: dict) -> tuple[float, str]:
    ctx = recall_body.get("context", "") or ""
    expected = probe.get("expected_keywords", []) or []
    forbidden = probe.get("forbidden_keywords", []) or []
    expected_empty = probe.get("expected_empty", False)

    if expected_empty:
        if ctx.strip() == "":
            return 1.0, "ok (empty as expected)"
        return 0.0, f"expected empty, got {len(ctx)} chars"

    missing = [k for k in expected if k.lower() not in ctx.lower()]
    leaked = [k for k in forbidden if k.lower() in ctx.lower()]

    if probe.get("axis") == "budget-respected":
        # Budget probe only cares about budget compliance.
        approx = _approx_tokens(ctx)
        if approx <= probe["max_tokens"] * 2:
            return 1.0, f"ok (~{approx} tok ≤ {probe['max_tokens']*2})"
        return 0.0, f"over budget: ~{approx} tok > {probe['max_tokens']*2}"

    if not missing and not leaked:
        return 1.0, "ok"
    parts = []
    if missing:
        parts.append(f"missing {missing}")
    if leaked:
        parts.append(f"leaked {leaked}")
    score = 0.5 if (not missing and leaked) or (missing and not leaked) else 0.0
    return score, "; ".join(parts)


def run() -> int:
    with httpx.Client(base_url=BASE_URL, timeout=60.0) as client:
        # liveness
        try:
            r = client.get("/health")
            r.raise_for_status()
        except Exception as e:
            print(f"service unreachable at {BASE_URL}: {e}")
            return 2

        print(f"== eval against {BASE_URL} ==")
        print("- resetting fixture users")
        reset(client)
        print("- ingesting fixtures")
        ingest(client)

        probes = json.loads(PROBES.read_text(encoding="utf-8"))["probes"]
        results = []
        per_axis: dict[str, list[float]] = defaultdict(list)

        print(f"- running {len(probes)} probes")
        for p in probes:
            r = client.post(
                "/recall",
                json={
                    "query": p["query"],
                    "session_id": p["session_id"],
                    "user_id": p["user_id"],
                    "max_tokens": p["max_tokens"],
                },
                headers=HEADERS,
            )
            r.raise_for_status()
            score, note = score_probe(p, r.json())
            results.append({"id": p["id"], "axis": p.get("axis", "other"), "score": score, "note": note})
            per_axis[p.get("axis", "other")].append(score)

        # also pull /users/{user}/memories for every fixture user so we have a
        # quality signal on the extraction side, not just /recall.
        per_user_counts: dict[str, tuple[int, int]] = {}
        for uid in sorted(_all_user_ids()):
            mems = client.get(f"/users/{uid}/memories", headers=HEADERS).json().get("memories", [])
            active = sum(1 for m in mems if m["active"])
            superseded = sum(1 for m in mems if not m["active"])
            per_user_counts[uid] = (active, superseded)
        active_count = sum(a for a, _ in per_user_counts.values())
        superseded_count = sum(s for _, s in per_user_counts.values())

    print()
    print(f"{'probe':30s} {'axis':24s} {'score':>5s}  note")
    print("-" * 90)
    for r in results:
        print(f"{r['id']:30s} {r['axis']:24s} {r['score']:5.2f}  {r['note']}")
    print()
    overall = sum(r["score"] for r in results) / max(1, len(results))
    print(f"overall: {overall:.2%}")
    print()
    print("per-axis:")
    for axis, scores in sorted(per_axis.items()):
        print(f"  {axis:30s} {sum(scores)/len(scores):.2%}  ({len(scores)} probes)")
    print()
    print(f"total memories: {active_count} active / {superseded_count} superseded")
    for uid, (a, s) in per_user_counts.items():
        print(f"  {uid}: {a} active / {s} superseded")

    LAST.write_text(
        json.dumps(
            {
                "base_url": BASE_URL,
                "overall": overall,
                "per_axis": {k: sum(v) / len(v) for k, v in per_axis.items()},
                "active_memories": active_count,
                "superseded_memories": superseded_count,
                "per_user_memory_counts": {
                    uid: {"active": a, "superseded": s}
                    for uid, (a, s) in per_user_counts.items()
                },
                "probes": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {LAST}")
    return 0


if __name__ == "__main__":
    sys.exit(run())
