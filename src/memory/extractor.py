"""Memory extraction.

Two stages, both produce a list of memory candidates of shape:

    {
      "type": "fact" | "preference" | "opinion" | "event",
      "category": str,
      "key": str | None,
      "value": str,
      "summary": str | None,
      "confidence": float,
      "source": "inferred_rule" | "inferred_llm",
      "evidence_message_ids": list[str],
    }

  - `rule_extract` — deterministic regex/template patterns for the high-
    precision facts (employment, location, pet, dietary, allergy, preference,
    correction). Sentences containing hypothetical / negation / third-party
    markers are skipped before any rule fires.
  - `llm_extract` — JSON-mode call to the configured chat model. Optional —
    short-circuits to `[]` when the helper is disabled or the call fails.

`extract` runs the rule pass; if the LLM helper is enabled, it runs that too
and merges rules-first (deterministic > inferred). Past-tense markers ("used
to", "previously") flip a candidate's key to "previous_*" so the supersede
chain reflects history.

`is_low_signal_for_recall` is exported for `recall.py` to reuse the same
predicates — same patterns, single source of truth.
"""

from __future__ import annotations

import json
import re
from typing import Any

from memory.conf import Settings

# ---------------------------------------------------------------------- regex
# All patterns are case-insensitive and match within a single message.
# We capture the canonical value (company, city, name, etc.) and let the
# consolidator decide if it supersedes anything.

_RX_FLAGS = re.IGNORECASE

# Past-tense / corrective markers — when one of these precedes a fact, we mark
# the candidate as "previous_*" so it does NOT replace the active fact silently.
_PAST_MARKERS = re.compile(
    r"\b(used to|previously|formerly|before|no longer|not (?:anymore|any longer))\b",
    _RX_FLAGS,
)

# Correction markers — "actually I meant X, not Y" style. We treat these as a
# strong signal that the *previous* turn's claim should be discarded; the new
# claim becomes the active value.
_CORRECTION = re.compile(
    r"\b(actually|sorry,?\s+(?:i\s+meant|not)|wait,?\s+i\s+meant|i\s+meant)\b",
    _RX_FLAGS,
)

# Hypothetical / counterfactual markers — sentences that contain these are
# describing things that aren't true. Rules MUST NOT extract from them, or
# we get bogus facts like "name=I'd, species=dog" from
# "if I had a dog I'd name it Pepperoni".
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

# Strong explicit negation. The original version required a specific verb
# ("have", "own", "live", "work", "like") after the negation, which let
# "I am not allergic to peanuts" through as a positive allergy and
# "I do not prefer concise answers" as a positive preference. Dropping the
# verb constraint catches both. Negative-preference statements like "I am
# NOT a morning person" are also dropped here — the LLM extractor (when
# enabled) is the one that captures them as `preference.X = false`.
_NEGATION = re.compile(
    r"\b(?:i\s+(?:do\s+not|don'?t|am\s+not|'?m\s+not|cannot|can'?t|"
    r"have\s+not|haven'?t|will\s+not|won'?t|never)|"
    r"i'?m\s+not)\b",
    _RX_FLAGS,
)

# Third-party referent markers — if a sentence is clearly about someone else
# (a friend, a sister, a colleague), the rule extractor should not pull facts
# attributed to them onto the user. Detected as "(my|the|her|his) <relation>
# <NAME> ..." or proper-noun-Subject-then-verb. The LLM is better at this;
# rules just back off.
# Only filter on relations that are *external* to the user's household. Things
# like partner/spouse/parent/kid often carry household-relevant facts (a
# partner's allergy is a household constraint), and we want those preserved.
_THIRD_PARTY_SUBJECT = re.compile(
    r"\b(?:my|the)\s+(?:friend|colleague|coworker|cousin|neighbor|boss|"
    r"acquaintance|classmate|teammate|roommate)\s+[A-Z]\w+\s+(?:just\s+)?"
    r"(?:got|joined|started|moved|lives|works|is|has|loves)",
    _RX_FLAGS,
)


def is_low_signal_for_recall(content: str) -> bool:
    """Predicate shared with recall.py.

    True for messages whose surface text would be misleading if surfaced as
    conversational context: corrections (where the corrected phrase still
    appears), hypotheticals/counterfactuals, explicit negations, and
    sentences clearly about a third party. `extractor` uses these same
    patterns to decide what NOT to extract; recall uses this helper to
    decide what NOT to surface as raw FTS context. One set of regexes,
    same answer in both directions.
    """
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
    """Treat the whole text as 'past'. Used by rules where the match position
    is unknown (pet, dietary). For employment/location which iterate matches,
    use ``_is_past_at`` so 'I used to work at Stripe, now I work at Notion'
    correctly classifies the second clause as present.
    """
    return bool(_PAST_MARKERS.search(text))


def _is_past_at(text: str, match_start: int) -> bool:
    """True iff a past marker appears before ``match_start`` AND no
    present-tense pivot ('now', 'currently', 'today', ...) interrupts
    between that past marker and the match.
    """
    pre = text[:match_start]
    last_past = -1
    for m in _PAST_MARKERS.finditer(pre):
        last_past = m.end()
    if last_past < 0:
        return False
    # If a present pivot appears after the past marker but before the match,
    # the match is in the present clause.
    middle = text[last_past:match_start]
    return _PRESENT_PIVOT.search(middle) is None


def _is_correction(text: str) -> bool:
    return bool(_CORRECTION.search(text))


# ============================================================== rule helpers


def _rule_employment(text: str) -> list[dict[str, Any]]:
    """Match employer + (optionally) role.

    Examples it should hit:
      "I work at Stripe."             → company=Stripe
      "I just joined Notion as a PM"  → company=Notion, role=PM
      "I'm an engineer at Stripe"     → company=Stripe, role=engineer
      "I'm a Product Manager at Notion"
    """
    out: list[dict[str, Any]] = []

    # "[just] (joined|started|am at|work at|am working at) <Company>" with optional " as a <role>"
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

    # "I'm a <role> at <Company>"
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

    # "Work as a <role>" / "I work as <role>"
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
    """Match location facts.

    Examples:
      "I live in NYC"                                    → current_city=NYC
      "I'm in Berlin"                                    → current_city=Berlin
      "We moved to Berlin from NYC two months ago"       → current=Berlin, previous=NYC
      "I just moved to Berlin from NYC last month."
    """
    out: list[dict[str, Any]] = []

    # "moved to <new> from <old>"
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

    # "moved to <new>"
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

    # "I live in <city>" / "I'm in <city>" / "and live in <city>"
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
    """Match pets — name + species when both present.

    Examples:
      "my dog Biscuit"
      "I have a dog named Biscuit"
      "my cat is named Pixel"
      "with my dog Biscuit"
    """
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
    # Bare "I have a <species>"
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
    # Match "allergic to X" without requiring "I am" — covers compound sentences
    # like "I'm vegetarian and allergic to shellfish".
    pat = re.compile(
        r"\ballergic\s+to\s+(?P<allergens>[\w ,&\-]+?)"
        r"(?=[\.\,\!\?\;\:]|$)",
        _RX_FLAGS,
    )
    for m in pat.finditer(text):
        raw = m.group("allergens")
        # Split "shellfish, peanuts, and dust" into parts.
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
    # Answer style — "I prefer X answers" / "please don't pad" / "keep it concise"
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
    """Detect 'actually X, not Y' / 'I meant X, not Y' patterns. Emits a `correction`
    candidate that the consolidator treats as a strong supersede signal — and
    importantly emits the X (positive value) under the right key, not Y.

    Examples:
      "actually, I meant Notion as a Product Manager, not as a PM intern"
      "wait, I meant Stripe, not Square"
    """
    out: list[dict[str, Any]] = []
    if not _is_correction(text):
        return out

    # "I meant X, not Y" — extract X.
    pat = re.compile(
        r"\bI\s+meant\s+(?P<x>[\w&'\-\. ]+?)(?:,?\s+not\s+(?P<y>[\w&'\-\. ]+))?"
        r"(?=[\.\,\!\?\;\:]|$)",
        _RX_FLAGS,
    )
    for m in pat.finditer(text):
        x = _norm(m.group("x"))
        # Try to interpret X as a role-at-company correction first.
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
        # else: leave the generic correction signal; LLM extraction handles it.
    return out


# ---------------------------------------------------------------- normalisers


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
    # Strip trailing junk words that crept in via greedy matching.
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
    # Reject if any token is a connector/stopword that shouldn't appear in
    # company / city names (e.g. "least another" from greedy matching).
    if any(t.lower() in _PROPER_BAD_TAILS for t in tokens):
        return None
    # Reject if it doesn't look like a proper noun phrase — at least one token
    # must start with an uppercase letter.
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
    # Roles shouldn't contain prepositions like "in", "for", "with" — those
    # mean the regex grabbed too much ("staying in Toronto for"). Bail.
    if any(t.lower() in _ROLE_BAD_TOKENS for t in tokens):
        return None
    # Reasonable role length: 1-5 words.
    if not (1 <= len(tokens) <= 5):
        return None
    # Common abbreviation expansion so the value is canonical.
    abbrev = {
        "PM": "Product Manager",
        "EM": "Engineering Manager",
        "SWE": "Software Engineer",
        "ML": "ML Engineer",
    }
    return abbrev.get(s, s) or None


# ----------------------------------------------------------------- orchestrator


_SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+|;\s+|\n+")
# Sub-clause boundaries inside a sentence. We split on these only for
# clauses that contain a negation marker — the goal is to KEEP the
# positive clause ("I am vegetarian") even when its sibling is negative
# ("I do not eat meat"). A plain comma is enough to separate them in
# practice, plus the explicit conjunctions.
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:,|;|\s+but\s+|\s+however\s+|\s+though\s+|\s+yet\s+|"
    r"\s+because\s+|\s+since\s+|\s+while\s+|\s+although\s+|\s+whereas\s+)\s*",
    _RX_FLAGS,
)


def _strip_negated_clauses(sentence: str) -> str:
    """Sentence contains a negation. Split into clauses and keep only the
    clauses that don't carry a negation marker. Examples:

      "I do not eat meat because I am vegetarian"
        → ["I am vegetarian"]

      "I do not have a dog, but I have a cat named Pixel"
        → ["I have a cat named Pixel"]

      "I can't eat shellfish because I am allergic to shellfish"
        → ["I am allergic to shellfish"]
    """
    clauses = _CLAUSE_SPLIT.split(sentence)
    return " ".join(c.strip() for c in clauses if c.strip() and not _NEGATION.search(c))


def _filter_eligible_sentences(text: str) -> list[str]:
    """Split a message into sentences and apply per-sentence eligibility
    for rule-based extraction:

      - Hypotheticals / counterfactuals → drop the whole sentence.
      - Third-party referent ("My friend Sarah just joined Stripe") → drop.
      - Negation ("I do not eat meat because I am vegetarian") → drop only
        the negated clause; the surviving clauses come back into play.

    The LLM extractor sees the full message — it can read context across
    clause boundaries that rules can't.
    """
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
    """Run every rule against one message's text. Order matters: corrections are
    higher-precedence than the bare employment match because a correction
    sentence often contains an old fragment we don't want to upsert.
    """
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
    """Drop duplicate (category, key, value) tuples within a single turn."""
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
    """Extract candidates from the user-authored messages of a turn.

    We deliberately ignore assistant + tool messages — those are model output and
    do not represent claims the user has made. Brief §4 lists the targets.
    """
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        text = m.get("content") or ""
        for c in _rule_extract_one(text):
            c["evidence_message_ids"] = [message_ids[i]] if i < len(message_ids) else []
            out.append(c)
    return _dedup(out)


# --------------------------------------------------------------------- LLM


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
    """Compact JSON the LLM sees — only user messages, with their indices."""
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
    helper,  # OpenAIHelper, but typed Any to avoid an import cycle
    messages: list[dict[str, Any]],
    message_ids: list[str],
) -> list[dict[str, Any]]:
    """LLM-driven extraction. Returns ``[]`` cleanly if the helper is disabled
    (no API key) or the call fails — extraction is best-effort.
    """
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
        # Translate evidence indices into message_ids.
        idxs = cand.pop("evidence_message_indices", [])
        cand["evidence_message_ids"] = [
            message_ids[i] for i in idxs if 0 <= i < len(message_ids)
        ]
        out.append(cand)
    return _dedup(out)


# --------------------------------------------------------- merge + orchestrator


def _merge_rules_first(
    rule_cands: list[dict[str, Any]],
    llm_cands: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rules dominate on (category, key) collisions — deterministic > inferred.
    LLM candidates fill in slots rules didn't claim.
    """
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


# Public async API used by app.py /turns.

async def extract(
    *,
    settings: Settings,
    helper=None,  # OpenAIHelper | None
    user_id: str | None,
    session_id: str,
    messages: list[dict[str, Any]],
    message_ids: list[str],
) -> list[dict[str, Any]]:
    """Run the rule pass; if the LLM helper is enabled, run it too and merge
    rules-first. Caller (POST /turns) handles the upsert.
    """
    rules = rule_extract(messages, message_ids)
    if helper is not None and helper.chat_enabled:
        try:
            llm_out = await llm_extract(
                helper=helper, messages=messages, message_ids=message_ids
            )
        except Exception as e:  # extraction is best-effort
            import logging

            logging.getLogger("memory").warning("llm_extract failed: %s", e)
            llm_out = []
        return _merge_rules_first(rules, llm_out)
    return rules
