"""Rule-based and LLM-driven memory extraction."""

from __future__ import annotations

import json
import re
from typing import Any

from memory.conf import Settings

_RX_FLAGS = re.IGNORECASE

_PAST_MARKERS = re.compile(
    r"\b(used to|previously|formerly|before|no longer|not (?:anymore|any longer))\b",
    _RX_FLAGS,
)

_CORRECTION = re.compile(
    r"\b(actually|sorry,?\s+(?:i\s+meant|not)|wait,?\s+i\s+meant|i\s+meant)\b",
    _RX_FLAGS,
)

_HYPOTHETICAL = re.compile(
    r"\b(if\s+i\s+(?:had|could|were|was|would|got|owned|lived|worked|knew)|"
    r"i\s+would\s+(?:have|like|love|buy|move|get|name|choose)|"
    r"i'?d\s+(?:have|like|love|buy|move|get|name|choose|reach|name\s+it|live)|"
    r"hypothetically|fictional(?:\s+thought\s+experiment)?|"
    r"thought\s+experiment|imagine\s+if|"
    r"in\s+a\s+different\s+(?:life|world|timeline)|"
    r"if\s+(?:money|time|circumstances)\s+were|"
    r"(?:next|some)\s+day\s+i\s+want\s+to|"
    r"someday\s+i)",
    _RX_FLAGS,
)

_NEGATION = re.compile(
    r"\b(?:i\s+(?:do\s+not|don'?t|am\s+not|'?m\s+not|cannot|can'?t|"
    r"have\s+not|haven'?t|will\s+not|won'?t|never)|"
    r"i'?m\s+not)\b",
    _RX_FLAGS,
)

# External relations only — partner/spouse/parent/kid are intentionally absent
# so household-level facts (e.g. a partner's allergy) survive.
_THIRD_PARTY_SUBJECT = re.compile(
    r"\b(?:my|the)\s+(?:friend|colleague|coworker|cousin|neighbor|boss|"
    r"acquaintance|classmate|teammate|roommate)\s+[A-Z]\w+\s+(?:just\s+)?"
    r"(?:got|joined|started|moved|lives|works|is|has|loves)",
    _RX_FLAGS,
)


def is_low_signal_for_recall(content: str) -> bool:
    return bool(
        _CORRECTION.search(content)
        or _HYPOTHETICAL.search(content)
        or _NEGATION.search(content)
        or _THIRD_PARTY_SUBJECT.search(content)
    )


def _norm(s: str) -> str:
    return " ".join(s.strip().split())


_PRESENT_PIVOT = re.compile(
    r"\b(now|currently|today|these\s+days|right\s+now|nowadays|at\s+the\s+moment|these\s+last)\b",
    _RX_FLAGS,
)


def _has_past(text: str) -> bool:
    return bool(_PAST_MARKERS.search(text))


def _is_past_at(text: str, match_start: int) -> bool:
    pre = text[:match_start]
    last_past = -1
    for m in _PAST_MARKERS.finditer(pre):
        last_past = m.end()
    if last_past < 0:
        return False
    middle = text[last_past:match_start]
    return _PRESENT_PIVOT.search(middle) is None


def _is_correction(text: str) -> bool:
    return bool(_CORRECTION.search(text))


def _rule_employment(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    pat1 = re.compile(
        r"\bI(?:'?m|\s+am)?\s+(?:just\s+|recently\s+)?"
        r"(?:joined|started\s+(?:at|working\s+at)|work(?:ing)?\s+at|am\s+at|landed\s+(?:a\s+job\s+)?at)\s+"
        r"(?P<company>[A-Z][\w&.\- ]{1,40}?)"
        r"(?:\s+as\s+(?:an?\s+|the\s+)?(?P<role>[A-Za-z][\w &/\-]{1,40}?))?"
        r"(?=[\.\,\!\?\;\:]|\s+(?:last|two|a\s+(?:week|month|year)|after|before|when|because|and|or|but|while|where)|$)",
        _RX_FLAGS,
    )
    for m in pat1.finditer(text):
        company = _clean_proper(m.group("company"))
        role = _clean_role(m.group("role")) if m.group("role") else None
        if not company:
            continue
        past = _is_past_at(text, m.start())
        out.append(_emp(company, past))
        if role:
            out.append(_emp_role(role, past))

    pat2 = re.compile(
        r"\bI(?:'?m|\s+am)\s+(?:an?\s+)?(?P<role>[A-Za-z][\w &/\-]{1,40}?)\s+at\s+"
        r"(?P<company>[A-Z][\w&.\- ]{1,40}?)"
        r"(?=[\.\,\!\?\;\:]|\s+(?:last|two|a\s+(?:week|month|year)|after|before|when|because|and|or|but|while|where)|$)",
        _RX_FLAGS,
    )
    for m in pat2.finditer(text):
        role = _clean_role(m.group("role"))
        company = _clean_proper(m.group("company"))
        past = _is_past_at(text, m.start())
        if company:
            out.append(_emp(company, past))
        if role:
            out.append(_emp_role(role, past))

    pat3 = re.compile(
        r"\b(?:I\s+)?work(?:ing)?\s+as\s+(?:an?\s+)?(?P<role>[A-Za-z][\w &/\-]{1,40}?)"
        r"(?=[\.\,\!\?\;\:]|\s+at\b|$)",
        _RX_FLAGS,
    )
    for m in pat3.finditer(text):
        role = _clean_role(m.group("role"))
        if role:
            past = _is_past_at(text, m.start())
            out.append(_emp_role(role, past))

    return out


def _emp(company: str, past: bool) -> dict[str, Any]:
    key = "previous_company" if past else "current_company"
    return {
        "type": "fact",
        "category": "employment",
        "key": key,
        "value": company,
        "summary": f"{'Previously' if past else 'Currently'} works at {company}",
        "confidence": 0.85,
        "source": "inferred_rule",
        "evidence_message_ids": [],
    }


def _emp_role(role: str, past: bool) -> dict[str, Any]:
    key = "previous_role" if past else "current_role"
    return {
        "type": "fact",
        "category": "employment",
        "key": key,
        "value": role,
        "summary": f"{'Previously a' if past else 'Works as a'} {role}",
        "confidence": 0.8,
        "source": "inferred_rule",
        "evidence_message_ids": [],
    }


def _rule_location(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    pat_move_pair = re.compile(
        r"\b(?:we|I)\s+(?:just\s+|recently\s+)?moved\s+to\s+"
        r"(?P<new>[A-Z][\w'\.\- ]{1,40}?)\s+from\s+(?P<old>[A-Z][\w'\.\- ]{1,40}?)"
        r"(?=[\.\,\!\?\;\:]|\s+(?:last|two|a\s+(?:week|month|year)|after|before|when|because|and|or|but|while|where)|$)",
        _RX_FLAGS,
    )
    for m in pat_move_pair.finditer(text):
        new = _clean_proper(m.group("new"))
        old = _clean_proper(m.group("old"))
        if new:
            out.append(_loc("current_city", new, summary=f"Currently lives in {new}"))
        if old:
            out.append(_loc("previous_city", old, summary=f"Previously lived in {old}"))

    if out:
        return out

    pat_move = re.compile(
        r"\b(?:we|I)\s+(?:just\s+|recently\s+)?moved\s+to\s+"
        r"(?P<new>[A-Z][\w'\.\- ]{1,40}?)"
        r"(?=[\.\,\!\?\;\:]|\s+(?:last|two|a\s+(?:week|month|year)|after|before|when|because|and|or|but|while|where)|$)",
        _RX_FLAGS,
    )
    for m in pat_move.finditer(text):
        new = _clean_proper(m.group("new"))
        if new:
            out.append(_loc("current_city", new, summary=f"Currently lives in {new}"))

    pat_live = re.compile(
        r"\b(?:(?:I|We)(?:'?m|\s+am)?\s+|and\s+)"
        r"(?:live\s+in|living\s+in|currently\s+in|based\s+in)\s+"
        r"(?P<city>[A-Z][\w'\.\- ]{1,40}?)"
        r"(?=[\.\,\!\?\;\:]|\s+(?:in\s+[A-Z]|with|and|because)|$)",
        _RX_FLAGS,
    )
    for m in pat_live.finditer(text):
        city = _clean_proper(m.group("city"))
        if not city:
            continue
        if _is_past_at(text, m.start()):
            out.append(_loc("previous_city", city, summary=f"Previously lived in {city}"))
        else:
            out.append(_loc("current_city", city, summary=f"Currently lives in {city}"))

    return out


def _loc(key: str, value: str, *, summary: str) -> dict[str, Any]:
    return {
        "type": "fact",
        "category": "location",
        "key": key,
        "value": value,
        "summary": summary,
        "confidence": 0.85,
        "source": "inferred_rule",
        "evidence_message_ids": [],
    }


def _rule_pet(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    species_word = r"(?P<species>dog|cat|bird|hamster|rabbit|fish|parrot|turtle)"
    pat = re.compile(
        rf"\b(?:my|our|a|the|have\s+a)\s+{species_word}"
        r"(?:\s+(?:named|called|that\s+is\s+called)|\s+(?:is|'s)\s+(?:named|called)|\s+)\s*"
        r"(?P<name>[A-Z][\w'\-]{1,30})"
        r"(?=[\.\,\!\?\;\:\s]|$)",
        _RX_FLAGS,
    )
    for m in pat.finditer(text):
        species = m.group("species").lower()
        name = m.group("name")
        if not name or name.lower() in {"and", "or", "the", "named", "called"}:
            continue
        out.append(
            {
                "type": "fact",
                "category": "pet",
                "key": "name",
                "value": name,
                "summary": f"Has a {species} named {name}",
                "confidence": 0.85,
                "source": "inferred_rule",
                "evidence_message_ids": [],
            }
        )
        out.append(
            {
                "type": "fact",
                "category": "pet",
                "key": "species",
                "value": species,
                "summary": f"Has a {species}",
                "confidence": 0.85,
                "source": "inferred_rule",
                "evidence_message_ids": [],
            }
        )
    if not out:
        pat2 = re.compile(rf"\bI\s+have\s+(?:an?\s+)?{species_word}\b", _RX_FLAGS)
        for m in pat2.finditer(text):
            species = m.group("species").lower()
            out.append(
                {
                    "type": "fact",
                    "category": "pet",
                    "key": "species",
                    "value": species,
                    "summary": f"Has a {species}",
                    "confidence": 0.7,
                    "source": "inferred_rule",
                    "evidence_message_ids": [],
                }
            )
    return out


def _rule_dietary(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if re.search(r"\b(I\s+am|I'?m)\s+(a\s+)?vegetarian\b", text, _RX_FLAGS):
        out.append(_dietary("dietary_style", "vegetarian", "Vegetarian"))
    if re.search(r"\b(I\s+am|I'?m)\s+(a\s+)?vegan\b", text, _RX_FLAGS):
        out.append(_dietary("dietary_style", "vegan", "Vegan"))
    if re.search(r"\b(I\s+am|I'?m)\s+pescatarian\b", text, _RX_FLAGS):
        out.append(_dietary("dietary_style", "pescatarian", "Pescatarian"))
    return out


def _dietary(key: str, value: str, summary: str) -> dict[str, Any]:
    return {
        "type": "fact",
        "category": "dietary",
        "key": key,
        "value": value,
        "summary": summary,
        "confidence": 0.9,
        "source": "inferred_rule",
        "evidence_message_ids": [],
    }


def _rule_allergy(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    pat = re.compile(
        r"\ballergic\s+to\s+(?P<allergens>[\w ,&\-]+?)"
        r"(?=[\.\,\!\?\;\:]|$)",
        _RX_FLAGS,
    )
    for m in pat.finditer(text):
        raw = m.group("allergens")
        parts = re.split(r",\s*|\s+and\s+", raw)
        for p in parts:
            v = _norm(p).lower()
            if v and len(v) > 1:
                out.append(
                    {
                        "type": "fact",
                        "category": "allergy",
                        "key": v.replace(" ", "_"),
                        "value": v,
                        "summary": f"Allergic to {v}",
                        "confidence": 0.9,
                        "source": "inferred_rule",
                        "evidence_message_ids": [],
                    }
                )
    return out


def _rule_preference(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if re.search(r"\b(?:concise|short|brief|terse|no\s+padding|don'?t\s+pad)\b", text, _RX_FLAGS):
        out.append(_pref("answer_style", "concise", "Prefers concise, direct answers"))
    elif re.search(r"\b(?:detailed|thorough|in[- ]depth|long[- ]form)\s+(?:answers?|responses?|replies)\b", text, _RX_FLAGS):
        out.append(_pref("answer_style", "detailed", "Prefers detailed answers"))
    return out


def _pref(key: str, value: str, summary: str) -> dict[str, Any]:
    return {
        "type": "preference",
        "category": "answer_style",
        "key": key,
        "value": value,
        "summary": summary,
        "confidence": 0.85,
        "source": "inferred_rule",
        "evidence_message_ids": [],
    }


def _rule_correction(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not _is_correction(text):
        return out

    pat = re.compile(
        r"\bI\s+meant\s+(?P<x>[\w&'\-\. ]+?)(?:,?\s+not\s+(?P<y>[\w&'\-\. ]+))?"
        r"(?=[\.\,\!\?\;\:]|$)",
        _RX_FLAGS,
    )
    for m in pat.finditer(text):
        x = _norm(m.group("x"))
        role_at = re.match(
            r"^(?P<company>[A-Z][\w&\.\- ]+?)\s+as\s+(?:an?\s+)?(?P<role>[A-Za-z][\w &/\-]+)$",
            x,
        )
        if role_at:
            out.append(
                _emp(_clean_proper(role_at.group("company")), past=False)
                | {"confidence": 0.95, "source": "inferred_rule"}
            )
            out.append(
                _emp_role(_clean_role(role_at.group("role")), past=False)
                | {"confidence": 0.95, "source": "inferred_rule"}
            )
    return out


_ROLE_BAD_TOKENS = {
    "for", "in", "on", "at", "with", "by", "to", "from", "and", "or",
    "but", "if", "the", "a", "an", "least", "most", "about", "another",
    "while", "where", "when",
}
_PROPER_BAD_TAILS = {
    "least", "most", "another", "more", "less", "still", "yet",
    "for", "at", "in", "on", "with", "by", "and", "or",
}


def _clean_proper(s: str | None) -> str | None:
    if not s:
        return None
    s = _norm(s)
    s = re.sub(
        r"\s+(last|two|three|four|five|a|an|the|today|yesterday)\s+(week|month|year|day|night)s?$",
        "",
        s,
        flags=_RX_FLAGS,
    )
    s = re.sub(r"\s+(working|on|in|at|with|for|by)\b.*$", "", s, flags=_RX_FLAGS)
    s = s.strip(" .,;:!?")
    if not s:
        return None
    tokens = s.split()
    if any(t.lower() in _PROPER_BAD_TAILS for t in tokens):
        return None
    if not any(t and t[0].isupper() for t in tokens):
        return None
    return s


def _clean_role(s: str | None) -> str | None:
    if not s:
        return None
    s = _norm(s)
    s = s.strip(" .,;:!?")
    if not s:
        return None
    tokens = s.split()
    if any(t.lower() in _ROLE_BAD_TOKENS for t in tokens):
        return None
    if not (1 <= len(tokens) <= 5):
        return None
    abbrev = {
        "PM": "Product Manager",
        "EM": "Engineering Manager",
        "SWE": "Software Engineer",
        "ML": "ML Engineer",
    }
    return abbrev.get(s, s) or None


_SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+|;\s+|\n+")
# Splits a sentence with a negation so the positive sibling clause can survive.
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:,|;|\s+but\s+|\s+however\s+|\s+though\s+|\s+yet\s+|"
    r"\s+because\s+|\s+since\s+|\s+while\s+|\s+although\s+|\s+whereas\s+)\s*",
    _RX_FLAGS,
)


def _strip_negated_clauses(sentence: str) -> str:
    clauses = _CLAUSE_SPLIT.split(sentence)
    return " ".join(c.strip() for c in clauses if c.strip() and not _NEGATION.search(c))


def _filter_eligible_sentences(text: str) -> list[str]:
    out: list[str] = []
    for s in _SENT_SPLIT.split(text):
        s = s.strip()
        if not s:
            continue
        if _HYPOTHETICAL.search(s):
            continue
        if _THIRD_PARTY_SUBJECT.search(s):
            continue
        if _NEGATION.search(s):
            kept = _strip_negated_clauses(s)
            if kept:
                out.append(kept)
            continue
        out.append(s)
    return out


def _rule_extract_one(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    sentences = _filter_eligible_sentences(text)
    safe_text = " ".join(sentences)
    if not safe_text:
        return out
    if _is_correction(safe_text):
        out.extend(_rule_correction(safe_text))
    else:
        out.extend(_rule_employment(safe_text))
    out.extend(_rule_location(safe_text))
    out.extend(_rule_pet(safe_text))
    out.extend(_rule_dietary(safe_text))
    out.extend(_rule_allergy(safe_text))
    out.extend(_rule_preference(safe_text))
    return out


def _dedup(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str | None, str]] = set()
    out: list[dict[str, Any]] = []
    for c in candidates:
        sig = (c["category"], c.get("key"), c["value"].strip().lower())
        if sig in seen:
            continue
        seen.add(sig)
        out.append(c)
    return out


def rule_extract(messages: list[dict[str, Any]], message_ids: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        text = m.get("content") or ""
        for c in _rule_extract_one(text):
            c["evidence_message_ids"] = [message_ids[i]] if i < len(message_ids) else []
            out.append(c)
    return _dedup(out)


_LLM_SYSTEM_PROMPT = (
    "You are the memory extractor for an AI agent. From a batch of conversation "
    "messages, identify any NEW durable claims the USER revealed about THEMSELVES "
    "— stable facts (employment, location, family, pets), preferences, opinions, "
    "events, dietary restrictions, allergies, hobbies. Be exhaustive on long "
    "messages: emit one candidate per distinct fact even if there are 10+.\n\n"
    "DO NOT EXTRACT (these are NOT memories about the user):\n"
    "  - Hypotheticals / counterfactuals: \"if I had a dog I'd name it X\", "
    "\"if I could afford it I'd move to X\", \"someday I might X\". Even if the "
    "user explicitly says it's a thought experiment.\n"
    "  - Sarcasm, jokes, rhetorical questions, complaints framed as praise.\n"
    "  - Facts about OTHER people: \"My friend Sarah just joined Stripe\" — "
    "Sarah's job is not the user's job. Same for siblings, colleagues, "
    "neighbors. Household relations (partner, spouse, parent, kid) MAY carry "
    "durable household-level facts: \"my partner Lin is allergic to cats\" → "
    "household.allergy = cats / relationship.partner = Lin.\n"
    "  - Transient or one-off wishes (\"I wish it were Friday\").\n"
    "  - Emotional outbursts.\n"
    "  - Plans the user explicitly said they will NOT do. \"I do not have a "
    "dog\" → no pet memory. \"I am NOT a morning person\" → IS a preference, "
    "capture as preference.morning_person = false.\n\n"
    "DO EXTRACT (these are durable):\n"
    "  - Personal facts: name, employer, role, city, neighborhood, family, "
    "pets, languages, fitness goals.\n"
    "  - Preferences: communication style, dietary, allergies, format.\n"
    "  - Opinions: stable views on topics, especially when user says \"I think\", "
    "\"my take is\", \"I love/hate X\". When the user updates an earlier opinion "
    "or fact, the consolidator detects this from a (category, key) collision — "
    "you don't need to flag it explicitly.\n"
    "  - Events / completed milestones: \"ran a 3:42 marathon\", \"got promoted\".\n\n"
    "Respond as STRICT JSON (no prose, no code fence). Schema:\n"
    "  {\"candidates\": [\n"
    "    {\n"
    "      \"type\": \"fact\" | \"preference\" | \"opinion\" | \"event\",\n"
    "      \"category\": short snake-case noun (employment, location, pet, "
    "dietary, allergy, answer_style, hobby, family, language, opinion_topic, "
    "fitness_goal, etc.),\n"
    "      \"key\": short snake-case noun for the slot the value fills (e.g. "
    "current_company, current_city, name, species, partner_name, "
    "primary_hobby). null when the claim is free-form (an opinion phrase, an "
    "event, a one-off observation).\n"
    "      \"value\": the canonical value the user stated (\"Notion\", "
    "\"Berlin\", \"Biscuit\", \"vegetarian\", \"long-distance running\").\n"
    "      \"summary\": one human-readable sentence (≤80 chars) suitable for "
    "an agent's context block,\n"
    "      \"confidence\": 0.0..1.0,\n"
    "      \"evidence_message_indices\": list of integer indices into the input "
    "messages array\n"
    "    }\n"
    "  ]}\n"
    "Return {\"candidates\": []} when nothing is worth remembering."
)


def _user_messages_payload(messages: list[dict[str, Any]]) -> str:
    items = []
    for i, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        items.append({"index": i, "content": (m.get("content") or "")[:1500]})
    return json.dumps({"messages": items}, ensure_ascii=False)


def _validate_llm_candidate(c: Any) -> dict[str, Any] | None:
    if not isinstance(c, dict):
        return None
    value = c.get("value")
    if not isinstance(value, str) or not value.strip():
        return None
    type_ = c.get("type") or "fact"
    if type_ not in {"fact", "preference", "opinion", "event"}:
        type_ = "fact"
    category = c.get("category") or "general"
    if not isinstance(category, str):
        return None
    category = category.strip().lower()[:50] or "general"
    key = c.get("key")
    if key is not None:
        key = key.strip().lower()[:50] or None if isinstance(key, str) else None
    summary = c.get("summary")
    if summary is not None and not isinstance(summary, str):
        summary = None
    try:
        confidence = float(c.get("confidence", 0.6))
    except (TypeError, ValueError):
        confidence = 0.6
    confidence = max(0.0, min(1.0, confidence))
    indices = c.get("evidence_message_indices") or []
    if not isinstance(indices, list):
        indices = []
    return {
        "type": type_,
        "category": category,
        "key": key,
        "value": value.strip()[:500],
        "summary": (summary or "").strip()[:200] or None,
        "confidence": confidence,
        "source": "inferred_llm",
        "evidence_message_indices": [i for i in indices if isinstance(i, int)],
    }


async def llm_extract(
    *,
    helper,
    messages: list[dict[str, Any]],
    message_ids: list[str],
) -> list[dict[str, Any]]:
    if helper is None or not helper.chat_enabled:
        return []
    payload = _user_messages_payload(messages)
    if payload == json.dumps({"messages": []}, ensure_ascii=False):
        return []
    parsed = await helper.chat_json(system=_LLM_SYSTEM_PROMPT, user=payload)
    if not isinstance(parsed, dict):
        return []
    raw_cands = parsed.get("candidates") or []
    if not isinstance(raw_cands, list):
        return []

    out: list[dict[str, Any]] = []
    for raw in raw_cands:
        cand = _validate_llm_candidate(raw)
        if cand is None:
            continue
        idxs = cand.pop("evidence_message_indices", [])
        cand["evidence_message_ids"] = [
            message_ids[i] for i in idxs if 0 <= i < len(message_ids)
        ]
        out.append(cand)
    return _dedup(out)


def _merge_rules_first(
    rule_cands: list[dict[str, Any]],
    llm_cands: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    seen: set[tuple[str, str | None]] = set()
    out: list[dict[str, Any]] = []
    for c in rule_cands:
        out.append(c)
        if c.get("key") is not None:
            seen.add((c["category"], c["key"]))
    for c in llm_cands:
        if c.get("key") is not None and (c["category"], c["key"]) in seen:
            continue
        out.append(c)
    return out


async def extract(
    *,
    settings: Settings,
    helper=None,
    user_id: str | None,
    session_id: str,
    messages: list[dict[str, Any]],
    message_ids: list[str],
) -> list[dict[str, Any]]:
    rules = rule_extract(messages, message_ids)
    if helper is not None and helper.chat_enabled:
        try:
            llm_out = await llm_extract(
                helper=helper, messages=messages, message_ids=message_ids
            )
        except Exception as e:
            import logging

            logging.getLogger("memory").warning("llm_extract failed: %s", e)
            llm_out = []
        return _merge_rules_first(rules, llm_out)
    return rules
