"""Recall — query analysis + scoring + budgeted assembly.

Pipeline:

  1. Analyze query → intent category (employment | location | pet | dietary |
     allergy | preference | history | open) + meaningful tokens. Optional
     query embedding if the LLM helper is enabled.
  2. Pull active + superseded structured memories for the user.
  3. Pull FTS message hits (cross-session by default for the same user).
     Drop messages whose surface text is hypothetical / corrective /
     third-party (`extractor.is_low_signal_for_recall`).
  4. Score every candidate with a heuristic blend — see `_score_memory` /
     `_score_message`. Off-topic queries land below the score floor and
     return an empty context. Recency decays smoothly.
  5. Assemble under `max_tokens` with tiktoken (cl100k_base). Priority order:
        Active facts (intent-matching first) ▶ history (only if asked) ▶ FTS
     The README documents this priority decision; a 50-token buffer keeps
     us under budget.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import tiktoken

from memory.extractor import is_low_signal_for_recall
from memory.openai_client import blob_to_vec
from memory.store import MemoryStore

_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text or ""))


# --------------------------------------------------------- intent / tokens

# Map of category → words a query about that category typically uses. We don't
# need to be exhaustive here; this is a soft signal that boosts a candidate's
# score when the query intent matches its category.
_CATEGORY_HINTS: dict[str, set[str]] = {
    "employment": {
        "work", "works", "working", "job", "jobs", "employer", "employs",
        "employed", "employment", "career", "company", "role", "position",
        "title", "occupation", "industry",
    },
    "location": {
        # Hint words that carry location semantics. "where" is deliberately
        # NOT here — it's a question word that often appears alongside
        # other intents (e.g. "where did the user previously WORK?" should
        # route to employment, not location).
        "live", "lives", "lived", "living", "city", "cities", "country",
        "located", "location", "based", "reside", "resides",
        "residence", "address", "moved", "move", "neighborhood",
    },
    "pet": {
        "pet", "pets", "dog", "dogs", "cat", "cats", "puppy", "kitten",
        "biscuit", "animal", "animals",
    },
    "dietary": {
        "eat", "eating", "diet", "dietary", "vegetarian", "vegan",
        "pescatarian", "carnivore", "meat", "food",
    },
    "allergy": {
        "allergy", "allergies", "allergic", "avoid", "intolerance", "intolerant",
    },
    "answer_style": {
        "answer", "answers", "response", "responses", "reply", "replies",
        "format", "tone", "concise", "brief", "detailed", "verbose",
        "preference", "prefer", "prefers",
    },
}

_HISTORY_MARKERS = re.compile(
    r"\b(used to|previously|formerly|before|past|earlier|prior|history|"
    r"originally|once|back then)\b",
    re.IGNORECASE,
)


_STOPWORDS = {
    # 1-3 char fillers
    "the", "a", "an", "is", "are", "was", "were", "be", "of", "on", "in", "at",
    "to", "from", "for", "with", "by", "as", "or", "and", "but", "not", "no",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "their", "our", "its", "any", "all", "one", "two", "now",
    "yes", "out", "up", "so", "if", "do", "did",
    # 4+ char common verbs / question words
    "been", "being", "does", "have", "has", "had",
    "this", "that", "these", "those",
    "what", "where", "when", "why", "how", "who", "whom", "which",
    "tell", "know", "knew", "about", "like", "just", "some", "many", "much", "more", "most",
    "user", "users", "person",
    "right", "exact", "exactly", "really",
    # Open-query fillers — words that appear in "tell me everything about
    # this user" / "what do we remember about this user" / "give me their
    # info". These should not gate a relevance match against memory text.
    "everything", "anything", "something", "nothing",
    "remember", "recall", "summarize", "summary", "summarise",
    "info", "infos", "information", "details", "detail", "profile",
    "give", "show", "list", "describe", "history", "context",
}


# Patterns that mark the request as open-ended ("tell me what you know
# about this user", "give me their profile") so the relevance gate doesn't
# accidentally drop everything when the meaningful tokens don't match
# any memory's haystack.
_OPEN_QUERY_PHRASE = re.compile(
    r"\b(tell\s+me|what\s+(?:do\s+(?:we|you)\s+)?(?:know|remember)|"
    r"give\s+me|describe|list\s+(?:their|the\s+user'?s)|"
    r"summari[sz]e|what(?:'s|\s+is)\s+(?:the\s+)?profile|"
    r"who\s+is\s+(?:this|the)\s+user|everything\s+(?:about|on)\s+(?:this|the)\s+user)",
    re.IGNORECASE,
)


def _is_open_query(query: str, q_tokens: set[str]) -> bool:
    """True for 'dump what you know' style queries. We surface all relevant
    memories instead of running them through the per-token relevance gate.
    """
    if not q_tokens:
        return True
    return bool(_OPEN_QUERY_PHRASE.search(query))


def _meaningful_tokens(query: str) -> set[str]:
    raw = re.findall(r"[A-Za-z][A-Za-z0-9'\-]+", query)
    out: set[str] = set()
    for t in raw:
        tl = t.lower()
        if tl.endswith("'s"):
            tl = tl[:-2]
        if len(tl) < 3 or tl in _STOPWORDS:
            continue
        out.add(tl)
    return out


def _detect_intents(query: str) -> set[str]:
    """Return the set of category names whose hint words appear in the query.

    A query can have multiple intents — "Where does the dog owner live?" hits
    both 'pet' and 'location'.
    """
    q = query.lower()
    raw = set(re.findall(r"[A-Za-z][A-Za-z0-9'\-]+", q))
    intents: set[str] = set()
    for cat, hints in _CATEGORY_HINTS.items():
        if raw & hints:
            intents.add(cat)
    return intents


def _wants_history(query: str) -> bool:
    return bool(_HISTORY_MARKERS.search(query))


# ----------------------------------------------------------- haystack helpers

def _token_matches_haystack(token: str, haystack: str) -> bool:
    t = token.lower()
    candidates = [t]
    if "-" in t:
        candidates.extend(p for p in t.split("-") if len(p) >= 3)
    for c in candidates:
        if c in haystack:
            return True
        if c.endswith("s") and len(c) > 3 and c[:-1] in haystack:
            return True
        if c.endswith("es") and len(c) > 4 and c[:-2] in haystack:
            return True
    return False


# `is_low_signal_for_recall` is imported from `extractor.py` — single source
# of truth for the hypothetical / negation / correction / third-party
# patterns. When the extractor refuses to make memory of a sentence, the
# matching FTS message gets dropped from recall by the same predicate.


# ------------------------------------------------------------ result holder

@dataclass
class RecallResult:
    context: str
    citations: list[dict[str, Any]] = field(default_factory=list)


# ----------------------------------------------------------------- scoring

def _recency_boost(updated_at: str | None) -> float:
    """0..0.5 boost based on how recently a memory was confirmed.

    Smooth exponential decay: fresh = 0.5, ~30 days old = 0.25, year old → 0.
    """
    if not updated_at:
        return 0.0
    try:
        if " " in updated_at and "T" not in updated_at:
            ts = datetime.strptime(updated_at, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=UTC
            )
        else:
            ts = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    days = max(0.0, (datetime.now(UTC) - ts).total_seconds() / 86400.0)
    return 0.5 * math.exp(-days / 30.0)


def _cosine(a, b) -> float:
    if a is None or b is None:
        return 0.0
    try:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    except Exception:
        return 0.0


def _score_memory(
    m: dict[str, Any],
    *,
    intents: set[str],
    q_tokens: set[str],
    session_id: str,
    wants_history: bool,
    open_query: bool,
    query_emb=None,
) -> float:
    """Score a memory candidate.

    The "active bonus" of +3.0 only applies when there's at least one signal
    that the memory is relevant to the query: matching intent, matching
    meaningful tokens, or the query is open-ended ("tell me everything"). Without
    that, an active memory still has a baseline contribution but well below
    `_MIN_MEMORY_SCORE` — so off-topic queries drop it.
    """
    haystack = " ".join(
        str(m.get(k) or "") for k in ("category", "key", "value", "summary")
    ).lower()
    intent_hit = m.get("category") in intents
    token_hit = bool(q_tokens) and any(
        _token_matches_haystack(t, haystack) for t in q_tokens
    )
    # Embedding similarity — only meaningful if both sides are populated.
    cos = 0.0
    if query_emb is not None:
        mem_vec = blob_to_vec(m.get("embedding"))
        if mem_vec is not None:
            cos = _cosine(query_emb, mem_vec)
    semantic_hit = cos >= 0.40

    relevance_hit = intent_hit or token_hit or semantic_hit

    if m["active"]:
        if not (relevance_hit or open_query):
            # No signal that this memory matches the query — drop below floor.
            return 0.0
        score = 3.0
    else:
        # Superseded memory. Even with a history-intent query, we MUST require
        # a relevance signal — otherwise unrelated old facts surface for any
        # `previously` query (e.g. asking about past employment lights up old
        # location/pet memories on confidence + recency alone).
        if not wants_history or not relevance_hit:
            return 0.0
        score = 2.0

    if intent_hit:
        score += 2.0
    if token_hit:
        score += 1.5
    score += 1.5 * max(0.0, cos)  # cosine in [0,1] becomes a 0-1.5 boost
    if m.get("session_id") == session_id:
        score += 1.0
    score += _recency_boost(m.get("updated_at"))
    score += float(m.get("confidence") or 0.0) * 0.5
    return score


def _score_message(
    h: dict[str, Any],
    *,
    intents: set[str],
    q_tokens: set[str],
    session_id: str,
    query_emb=None,
) -> float:
    """Score a message FTS hit. We require either a meaningful-token hit OR a
    strong embedding similarity — otherwise bm25's stopword matches dominate
    and bring in irrelevant snippets.
    """
    content = (h.get("content") or "").lower()
    token_hit = bool(q_tokens) and any(_token_matches_haystack(t, content) for t in q_tokens)
    cos = 0.0
    if query_emb is not None:
        msg_vec = blob_to_vec(h.get("embedding"))
        if msg_vec is not None:
            cos = _cosine(query_emb, msg_vec)
    semantic_hit = cos >= 0.45  # higher bar than memories — message text is noisier

    if not token_hit and not semantic_hit:
        return 0.0

    score = 0.0
    rank = float(h.get("rank") or 0.0)
    score += max(0.0, 4.0 - rank * 0.2)
    if token_hit:
        score += 1.5
    score += 1.5 * max(0.0, cos)
    for cat in intents:
        if cat in content or any(h_word in content for h_word in _CATEGORY_HINTS[cat]):
            score += 0.5
            break
    if h.get("session_id") == session_id:
        score += 1.0
    return score


# --------------------------------------------------------- formatters

def _format_active_memory(m: dict[str, Any], history: list[dict[str, Any]]) -> str:
    base = m.get("summary") or m.get("value") or ""
    if history:
        prev_values = [s.get("value") for s in history if s.get("value")]
        if prev_values:
            base = f"{base} (previously {', '.join(prev_values)})"
    return f"- {base}"


def _format_past_memory(m: dict[str, Any]) -> str:
    base = m.get("summary") or m.get("value") or ""
    return f"- {base}"


def _snippet(content: str, max_chars: int = 220) -> str:
    content = " ".join(content.split())
    if len(content) <= max_chars:
        return content
    return content[: max_chars - 1].rstrip() + "…"


def _build_history_index(memories: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_id = {m["id"]: m for m in memories}
    chains: dict[str, list[dict[str, Any]]] = {}
    for m in memories:
        if not m["active"]:
            continue
        chain: list[dict[str, Any]] = []
        cursor = m.get("supersedes")
        while cursor and cursor in by_id:
            prev = by_id[cursor]
            chain.append(prev)
            cursor = prev.get("supersedes")
        chains[m["id"]] = chain
    return chains


# --------------------------------------------------------------------- main

# Score thresholds — anything below this is "not relevant enough to surface".
_MIN_MEMORY_SCORE = 1.5
_MIN_MESSAGE_SCORE = 2.0
_BUFFER_TOKENS = 50  # headroom under max_tokens


async def recall(
    *,
    store: MemoryStore,
    helper=None,  # OpenAIHelper | None
    user_id: str | None,
    session_id: str,
    query: str,
    max_tokens: int,
) -> RecallResult:
    if not query.strip():
        return RecallResult(context="", citations=[])

    intents = _detect_intents(query)
    q_tokens = _meaningful_tokens(query)
    wants_history = _wants_history(query)
    # An "open query" is one that asks for the user's profile/everything
    # in general — either no meaningful tokens after stopword filtering, or
    # a phrase like "tell me ... about this user". We surface all relevant
    # memories instead of gating on per-token haystack hits.
    open_query = _is_open_query(query, q_tokens)

    # Optional: query embedding once, reused everywhere.
    query_emb = None
    if helper is not None and helper.embed_enabled:
        try:
            query_emb = await helper.embed_one(query)
        except Exception:
            query_emb = None

    # ---- candidates --------------------------------------------------------
    # When user_id is set, memories are user-scoped (cross-session). When
    # user_id is None, fall back to session-scoped memories so anonymous
    # sessions still see their own structured facts.
    all_memories: list[dict[str, Any]] = []
    if user_id is not None:
        all_memories = await store.list_memories(user_id)
    elif session_id:
        all_memories = await store.list_session_memories(session_id)

    history_index = _build_history_index(all_memories)

    scored_active: list[tuple[float, dict[str, Any]]] = []
    scored_past: list[tuple[float, dict[str, Any]]] = []
    for m in all_memories:
        s = _score_memory(
            m, intents=intents, q_tokens=q_tokens, session_id=session_id,
            wants_history=wants_history, open_query=open_query,
            query_emb=query_emb,
        )
        if s < _MIN_MEMORY_SCORE:
            continue
        if m["active"]:
            scored_active.append((s, m))
        elif wants_history:
            scored_past.append((s, m))

    scored_active.sort(key=lambda x: x[0], reverse=True)
    scored_past.sort(key=lambda x: x[0], reverse=True)

    # FTS over messages — only run if the query has meaningful tokens. The
    # original code attempted a "semantic-only" fallback (scan all recent
    # messages then rerank by cosine), but `search_messages(query="", ...)`
    # short-circuits to [] for empty sanitized queries, making the branch
    # dead. Removing it keeps recall predictable; a real recent-messages
    # cursor would need its own store method, mocked-embedding tests, and a
    # tight bound on candidate count — deferred.
    fts_hits: list[dict[str, Any]] = []
    if q_tokens:
        raw = await store.fts_messages(
            user_id, query, limit=20, session_id=session_id,
            cross_session=user_id is not None,
        )
        # filter messages whose surface text would mislead recall — corrections,
        # hypotheticals, third-party subjects.
        cleaned: list[dict[str, Any]] = []
        for h in raw:
            content = h.get("content") or ""
            if is_low_signal_for_recall(content):
                continue
            cleaned.append(h)
        scored_msgs = [
            (
                _score_message(
                    h, intents=intents, q_tokens=q_tokens, session_id=session_id,
                    query_emb=query_emb,
                ),
                h,
            )
            for h in cleaned
        ]
        scored_msgs.sort(key=lambda x: x[0], reverse=True)
        fts_hits = [h for s, h in scored_msgs if s >= _MIN_MESSAGE_SCORE]

    # If a category is intended and we have active memories of that category,
    # suppress FTS hits that would surface the user's *previous* belief raw —
    # the structured memory already encodes the supersession.
    if intents and scored_active:
        active_categories = {m["category"] for _, m in scored_active}
        if active_categories & intents:
            superseded_values = {
                (m.get("value") or "").lower()
                for m in all_memories
                if not m["active"] and m["category"] in (active_categories & intents)
            }
            if superseded_values:
                fts_hits = [
                    h for h in fts_hits
                    if not any(v and v in (h.get("content") or "").lower() for v in superseded_values)
                ]

    # ---- assembly ---------------------------------------------------------
    budget = max(1, max_tokens) - _BUFFER_TOKENS
    if budget < 1:
        budget = max(1, max_tokens)

    sections: list[str] = []
    citations: list[dict[str, Any]] = []
    used = 0

    # 1. Known facts (active memories ranked by score)
    if scored_active:
        head = "## Known facts about this user"
        bullets: list[str] = []
        head_cost = _count_tokens(head)
        used_section = head_cost
        for s, m in scored_active:
            line = _format_active_memory(m, history_index.get(m["id"], []))
            cost = _count_tokens(line + "\n")
            if used + used_section + cost > budget:
                break
            bullets.append(line)
            used_section += cost
            if m.get("source_turn"):
                citations.append({
                    "turn_id": m["source_turn"],
                    "score": round(s, 4),
                    "snippet": m.get("summary") or m.get("value") or "",
                })
        if bullets:
            sections.append(head + "\n" + "\n".join(bullets))
            used += used_section

    # 2. Past facts — only when explicitly asked
    if wants_history and scored_past and used < budget:
        head = "## Past facts (superseded)"
        bullets = []
        used_section = _count_tokens(head)
        for s, m in scored_past:
            line = _format_past_memory(m)
            cost = _count_tokens(line + "\n")
            if used + used_section + cost > budget:
                break
            bullets.append(line)
            used_section += cost
            if m.get("source_turn"):
                citations.append({
                    "turn_id": m["source_turn"],
                    "score": round(s + 2.0, 4),  # undo the active penalty in citation score
                    "snippet": m.get("summary") or m.get("value") or "",
                })
        if bullets:
            sections.append(head + "\n" + "\n".join(bullets))
            used += used_section

    # 3. FTS message context — last priority; drops first under tight budget.
    if fts_hits and used < budget:
        head = "## Relevant from recent conversations"
        bullets = []
        used_section = _count_tokens(head)
        for h in fts_hits:
            snip = _snippet(h["content"])
            # Prefer the user-supplied turn timestamp (ISO-8601 from /turns)
            # over the ingestion timestamp on `messages.created_at` — they
            # diverge for replayed historical conversations.
            ts_raw = h.get("turn_timestamp") or h.get("created_at") or ""
            ts = ts_raw[:10]
            line = f"- [{ts}] {snip}"
            cost = _count_tokens(line + "\n")
            if used + used_section + cost > budget:
                break
            bullets.append(line)
            used_section += cost
            citations.append({
                "turn_id": h["turn_id"],
                "score": round(max(0.0, 4.0 - float(h.get("rank") or 0.0) * 0.2), 4),
                "snippet": snip,
            })
        if bullets:
            sections.append(head + "\n" + "\n".join(bullets))
            used += used_section

    if not sections:
        return RecallResult(context="", citations=[])

    return RecallResult(context="\n\n".join(sections), citations=citations)
