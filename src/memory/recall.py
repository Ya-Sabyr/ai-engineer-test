"""Recall — query analysis + scoring + budgeted assembly.

v3 — full hybrid scoring:

  1. Analyze query → intent category (employment | location | pet | dietary |
     allergy | preference | history | open) + meaningful tokens.
  2. Pull active + superseded structured memories for the user.
  3. Pull FTS-message hits (cross-session by default for the same user).
  4. Score every candidate with a heuristic blend (see _score_memory /
     _score_message). Memory wins by default; off-topic queries get the empty
     result. Recency decays smoothly.
  5. Assemble under max_tokens with tiktoken (cl100k_base). Priority order is
     explicit and documented in the README:
        Active facts (intent-matching first) ▶ history (only if asked) ▶ FTS
     We always reserve at least 50 tokens of headroom to stay under the
     declared budget.

LLM extraction (v4) and multi-hop sub-query decomposition (v5) layer on top of
this; the scoring scaffold is designed to absorb both without a rewrite.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import tiktoken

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
        "live", "lives", "lived", "living", "city", "cities", "country",
        "where", "located", "location", "based", "reside", "resides",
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
    "tell", "know", "about", "like", "just", "some", "many", "much", "more", "most",
    "user", "users", "person",
    "right", "exact", "exactly", "really",
}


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
    both 'pet' and 'location'. v5 uses this for sub-query routing.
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


_CORRECTION_HINT = re.compile(
    r"\b(actually,?\s+i\s+meant|sorry,?\s+i\s+meant|i\s+meant|wait,?\s+i\s+meant|"
    r"not\s+(?:as|at|a)\s+\w)",
    re.IGNORECASE,
)

# Hypothetical / counterfactual markers — same set the extractor uses to skip
# rule-based extraction. We also filter FTS hits that contain these so the
# raw message text doesn't leak into recall after the extractor correctly
# refused to make memory of it.
_HYPOTHETICAL_HINT = re.compile(
    r"\b(if\s+i\s+(?:had|could|were|was|would|got|owned|lived|worked|knew)|"
    r"i\s+would\s+(?:have|like|love|buy|move|get|name|choose)|"
    r"i'?d\s+(?:have|like|love|buy|move|get|name|choose|reach|name\s+it|live)|"
    r"hypothetically|fictional(?:\s+thought\s+experiment)?|"
    r"thought\s+experiment|imagine\s+if|"
    r"i\s+(?:do\s+not|don'?t|am\s+not|'?m\s+not)\s+(?:have|own))",
    re.IGNORECASE,
)

# Third-party referent markers — message clearly about someone else.
_THIRD_PARTY_HINT = re.compile(
    r"\b(?:my|the)\s+(?:friend|colleague|coworker|cousin|neighbor|boss|"
    r"acquaintance|classmate|teammate|roommate)\s+[A-Z]\w+\s+(?:just\s+)?"
    r"(?:got|joined|started|moved|lives|works|is|has|loves)",
    re.IGNORECASE,
)


def _is_low_signal_for_recall(content: str) -> bool:
    """Return True for messages whose surface text would be misleading if
    surfaced as conversational context — corrections (where the corrected
    phrase still appears), hypotheticals, and third-party-subject sentences.

    The extractor already refuses to make memory of these. This is the
    matching recall-side filter so the raw text doesn't bypass the
    structured-memory layer.
    """
    return bool(
        _CORRECTION_HINT.search(content)
        or _HYPOTHETICAL_HINT.search(content)
        or _THIRD_PARTY_HINT.search(content)
    )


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

    score = 0.0
    if m["active"]:
        if intent_hit or token_hit or open_query or semantic_hit:
            score += 3.0
    else:
        # Superseded memory — only relevant when caller asked about history.
        if wants_history:
            if intent_hit or token_hit or semantic_hit:
                score += 2.0
        else:
            score -= 2.0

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
    # An "open query" has no meaningful tokens — e.g. "Tell me about this user."
    # Stopword filtering is what makes this true; we surface all memories then.
    open_query = not q_tokens

    # Optional: query embedding once, reused everywhere.
    query_emb = None
    if helper is not None and helper.embed_enabled:
        try:
            query_emb = await helper.embed_one(query)
        except Exception:
            query_emb = None

    # ---- candidates --------------------------------------------------------
    all_memories: list[dict[str, Any]] = []
    if user_id is not None:
        all_memories = await store.list_memories(user_id)

    history_index = _build_history_index(all_memories)

    scored_active: list[tuple[float, dict[str, Any]]] = []
    scored_past: list[tuple[float, dict[str, Any]]] = []
    for m in all_memories:
        s = _score_memory(
            m, intents=intents, q_tokens=q_tokens, session_id=session_id,
            wants_history=wants_history, open_query=open_query,
            query_emb=query_emb,
        )
        if m["active"]:
            if s >= _MIN_MEMORY_SCORE:
                scored_active.append((s, m))
        else:
            if wants_history and s + 2.0 >= _MIN_MEMORY_SCORE:  # undo the active penalty for sort
                scored_past.append((s, m))

    scored_active.sort(key=lambda x: x[0], reverse=True)
    scored_past.sort(key=lambda x: x[0], reverse=True)

    # FTS over messages — run if there are meaningful tokens OR if we have a
    # query embedding (semantic recall on no-overlap paraphrasings).
    fts_hits: list[dict[str, Any]] = []
    if q_tokens or query_emb is not None:
        raw = await store.fts_messages(
            user_id, query, limit=20, session_id=session_id,
            cross_session=user_id is not None,
        )
        # If we have a query embedding and FTS missed everything (no token
        # overlap at all), fall back to scanning the user's recent messages
        # and reranking by cosine.
        if query_emb is not None and not raw and user_id is not None:
            recent = await store.search_messages(
                query="", user_id=user_id, session_id=None, limit=0,
            )
            raw = recent  # may still be empty
        # filter messages whose surface text would mislead recall — corrections,
        # hypotheticals, third-party subjects.
        cleaned: list[dict[str, Any]] = []
        for h in raw:
            content = h.get("content") or ""
            if _is_low_signal_for_recall(content):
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
            ts = (h.get("created_at") or "")[:10]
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
