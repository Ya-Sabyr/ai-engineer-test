# Memory Service

A Dockerized memory service for an AI agent. Ingests conversation turns, extracts
structured knowledge, and answers recall queries that decide what context the agent
sees on the next turn.

> Submission for the Higgsfield AI Engineering Challenge. The full brief is in
> [`Higgsfield AI Engineering Challenge 7048a57c179583f794368104857d6212.md`](./Higgsfield%20AI%20Engineering%20Challenge%207048a57c179583f794368104857d6212.md).

## Quick start

```bash
docker compose up -d
until curl -sf localhost:8080/health; do sleep 1; done

# Once the service is up, run the brief's smoke test or the self-eval:
make smoke               # equivalent of the brief §7 smoke flow
make eval                # full self-eval against the easy fixture
make eval-hard           # the harder fixture (long context, sarcasm, third-party)
```

For local development without Docker, `make run` starts uvicorn on :8080 with
auto-reload.

### With an LLM key

Environment variables are documented in `.env.example`. **None are required** —
the service runs without an `OPENAI_API_KEY` using deterministic rule-based
extraction and FTS-only recall. With a key, an LLM extraction pass + (optional)
embedding rerank are added.

**Plain OpenAI:**

```bash
echo 'OPENAI_API_KEY=sk-...' > .env
docker compose up -d        # docker compose reads .env automatically
```

**Azure OpenAI:**

```bash
cat > .env <<EOF
OPENAI_API_KEY=<azure-key>
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2025-01-01-preview
MEMORY_EXTRACTION_MODEL=<your-chat-deployment-name>
MEMORY_EMBEDDING_MODEL=<your-embed-deployment-name>   # or "" to disable
EOF
docker compose up -d
```

Verify the container picked it up:

```bash
docker compose logs memory | grep 'OpenAI client'
# OpenAI client = OpenAI            ← plain OpenAI
# OpenAI client = Azure (https://...)  ← Azure
```

The pytest suite includes an inline LLM-on test
(`test_self_eval.py::test_hard_fixture_llm_on_above_floor`) that auto-skips
without creds and asserts ≥85% on the hard fixture when they're present.
Run it explicitly:

```bash
OPENAI_API_KEY=sk-... PYTHONPATH=src uv run pytest tests/test_self_eval.py -v
```

## Architecture (1-minute version)

```
                  ┌────────────────────────────────────────┐
   POST /turns ──▶│  app.py: validate → store → extract →  │── 201
                  │           index → respond              │
   POST /recall ──▶│  app.py → recall.py: analyze query →  │── context + citations
                  │  candidate gen (FTS + memories) →      │
                  │  score → assemble under max_tokens     │
                  └──────────────┬─────────────────────────┘
                                 │
                                 ▼
                ┌──────────────────────────────────────┐
                │  store.py (aiosqlite, single conn)   │
                │  ┌─────────┐ ┌──────────┐ ┌────────┐ │
                │  │ turns   │ │ messages │ │memories│ │
                │  │         │ │  + FTS5  │ │        │ │
                │  └─────────┘ └──────────┘ └────────┘ │
                │       SQLite, WAL, Docker volume     │
                └──────────────────────────────────────┘
```

**Backing store:** SQLite (file on a Docker volume). FTS5 for keyword recall;
embeddings stored as BLOB and brute-force cosine for rerank. Defended in §"Why SQLite".

**Extraction:** rules first (deterministic, high precision), optional OpenAI
JSON-mode pass second. Both write into the same typed `memories` table.

**Recall:** hybrid scoring — active structured memories carry the most weight,
then category-intent match, then FTS hit, then embedding cosine, then session
affinity, then recency. Superseded memories are penalized but kept; they resurface
on temporal queries ("used to", "previously"). Token budget enforced with tiktoken.

## Endpoints

See the brief §3 for the contract. Implemented exactly as specified.

| | |
|-|-|
| `GET /health` | liveness |
| `POST /turns` | ingest a turn (synchronous extraction) |
| `POST /recall` | get formatted context for the next agent turn |
| `POST /search` | structured search results |
| `GET /users/{user_id}/memories` | inspect structured memories |
| `DELETE /sessions/{session_id}` | delete session data |
| `DELETE /users/{user_id}` | delete user data |

## Running

| | |
|-|-|
| `make bootstrap` | `uv sync` (Python 3.12+, uv ≥ 0.5) |
| `make run` | local dev server (uvicorn --reload, port 8080) |
| `make test` | pytest — full unit suite incl. inline self-eval |
| `make eval` | run `fixtures/eval.py` against `BASE_URL` (default `localhost:8080`) |
| `make eval-hard` | run the harder fixture (sarcasm, third-party, long context) |
| `make eval-all` | both fixtures back-to-back |
| `make smoke` | equivalent of the brief §7 smoke flow against `localhost:8080` (uses `python -m json.tool` for pretty-print and propagates `MEMORY_AUTH_TOKEN` if set) |
| `make lint` / `make format` | `ruff check` / `ruff format` |
| `make clean` | wipe local SQLite + caches |

For Docker, just use `docker compose up -d` / `docker compose down` directly —
no Make wrapper to avoid drift between the brief's commands and ours.

## Why SQLite

- Zero ops, single file, persistence trivial via Docker volume.
- FTS5 is excellent for keyword matches and supports BM25.
- Embeddings as BLOB + brute-force cosine in Python is fine at this scale.
- WAL mode handles the eval's concurrency.
- Postgres+pgvector adds operational surface (extra container, wait-for-ready) without
  retrieval benefits at the eval's scale.

## Extraction pipeline

1. Persist `turns` row + N `messages` rows (`messages_fts` triggers fire).
2. Optional message embedding pass (skipped without an API key).
3. Sentence-level filter — drop hypothetical, third-party-subject, and
   pure-negation sentences before any rule fires. For mixed-negation
   sentences ("I do not eat meat because I am vegetarian"), split on
   clause boundaries and keep the non-negated clauses ("I am vegetarian").
4. Rules pass — regex/templates for high-precision facts (location,
   employment, pets, preferences, dietary, allergies, corrections,
   temporal markers). Position-aware past detection so
   "I used to work at Stripe, now I work at Notion" classifies Notion as
   present, Stripe as previous.
5. Optional LLM pass — `gpt-4o-mini` JSON mode, structured candidates with
   `{type, category, key, value, summary, confidence,
   evidence_message_indices}`. Code-fence-tolerant parsing.
6. Consolidation — same `(user_id, category, key)` with same value
   → confirm (bump confidence). Different value → INSERT new with
   `supersedes=old.id`, set `old.active=0`. History is preserved, never
   deleted. Anonymous (user_id=NULL) memories are scoped by session_id
   so two anonymous sessions don't collide.

What is intentionally not extracted: one-off plans, sarcasm, transient
wishes, emotional outbursts, hypotheticals, third-party-subject claims.
Both the rule layer and the LLM prompt enforce this; the recall layer
also drops messages whose surface text carries those markers.

## Recall strategy

`/recall` returns a formatted context block under `max_tokens`. Pipeline:

1. **Analyze** the query — meaningful tokens (length ≥3, not in the
   stopword list, possessive-`'s` stripped, hyphen-split for multi-word
   tokens), intent categories from a hint dictionary, history-intent
   marker, and an `open_query` flag for "tell me everything"-style asks.
2. **Candidate gen** for the user_id (cross-session by default for the
   same user; session-scoped when user_id is NULL):
   - All structured memories for that user (active + superseded).
   - FTS hits over messages with the corrected-/hypothetical-/third-party
     filter applied.
3. **Score blend** per candidate (memory):
   - +3.0 active memory IF intent or token or semantic hit (or open query).
     Without any signal, the active bonus is zero — off-topic queries
     drop below the floor.
   - +2.0 intent-category match · +1.5 token hit
   - +1.5 × cosine (when embeddings enabled) · +1.0 same session
   - +0..0.5 recency boost (exp decay over 30 days)
   - +0.5 × confidence
   - Superseded memories require the same relevance signal AND a
     history-intent query to surface; otherwise score = 0.
4. **Threshold** at 1.5 → cold/off-topic queries return
   `{"context": "", "citations": []}`.
5. **Assemble** under `max_tokens` with tiktoken (cl100k_base, 50-token
   buffer):
   - `## Known facts about this user` — active memory bullets, with the
     supersedes chain inlined as `(previously X)`.
   - `## Past facts (superseded)` — only when `wants_history` is true.
   - `## Relevant from recent conversations` — top message snippets,
     timestamped from the user-supplied `turns.timestamp`, not the row's
     ingestion time.
6. **Citations** for every bullet → `{turn_id, score, snippet}`.

`/recall` does NOT shadow the `memories` table in FTS — recall ranks
structured memories on intent + token + cosine, and adding a
`memories_fts` table would be unused write tax on every upsert.

### Priority under tight budget

Order: active structured facts ▶ query-relevant superseded facts (only
when asked) ▶ recent conversation snippets. The reasoning: the agent
needs current truth about the user before it needs history before it
needs episodic recall. This is the design call the brief asks us to
defend.

## Fact evolution

Stripe → Notion (employment), NYC → Berlin (location), Vim → VS Code
(preference) all produce a new active memory + the old one set
`active=0` with `supersedes` chained. `/users/{user_id}/memories`
exposes the full chain (`id`, `type`, `category`, `key`, `value`,
`summary`, `confidence`, `source`, `source_session`, `source_turn`,
`created_at`, `updated_at`, `supersedes`, `active`).

`DELETE /sessions/{id}` repairs the chain across the deletion: surviving
rows whose `supersedes` pointed at a deleted row get **relinked** to the
first surviving ancestor (so A→B→C with B deleted becomes C→A, not
C→NULL), and active rows being deleted promote their closest surviving
ancestor back to `active=1` so the user is never left with zero current
facts in a slot.

**Opinion arcs** ("love → mixed → contextual"): the data model carries
`supersedes` chain pointers and the recall layer reads them, but a
dedicated arc-folding renderer is deliberately out of scope. For now
the most-recent active opinion wins; CHANGELOG entries v5/v9 document
the gap and the deferred work.

## Cross-session scoping

Memories with a `user_id` are visible across all of that user's sessions by default.
Memories without a `user_id` (purely session-scoped) are only visible inside their
own session. The brief's smoke test depends on cross-session sharing for the same
user (ingest in `smoke-1`, recall in `smoke-2`). This is a deliberate design choice;
the alternative (strict per-session isolation) would make most agent UX impossible.

## Failure modes

- **No `OPENAI_API_KEY`** → rule-based extraction only, FTS-only recall, no
  embedding rerank. Service still passes the contract; quality lower.
- **Slow disk** → SQLite WAL absorbs writes; reads stay fast. Worst case `/turns`
  takes a few hundred ms.
- **Oversized payload** → 413; handler trims to a hard ceiling before extraction.
- **Bad JSON / missing fields** → 422 from FastAPI/Pydantic.
- **Unicode oddities** → SQLite is UTF-8; `ensure_ascii=False` everywhere; no crash.
- **Cold session / off-topic query** → empty context, never an error.
- **Restart mid-write** → SQLite's WAL recovers; partially-written turns are rolled back.

## Tests

`make test` runs:

| | |
|-|-|
| `test_contract.py` | every endpoint, exact shapes, status codes, auth |
| `test_persistence.py` | write turns → close+reopen DB → recall — survives |
| `test_robustness.py` | malformed JSON, missing fields, oversized, unicode, concurrent sessions |
| `test_extract.py` | every rule pattern (employment, location, pet, dietary, allergy, preference, correction) |
| `test_llm_extract.py` | LLM extractor with mocked OpenAI client (well-formed + garbage + empty + missing fields) |
| `test_openai_helper.py` | code-fence-tolerant JSON parser, blob↔vec round-trip |
| `test_supersede.py` | job change, location change, correction filtering, history-on-temporal-query |

`make eval` runs `fixtures/eval.py` end-to-end against a running service and prints
recall@k by axis (fact-evolution, paraphrase, multi-hop, noise-resistance, etc.)
against `fixtures/recall_probes.json`. The latest result is written to
`fixtures/eval.last.json` so each CHANGELOG entry can quote real deltas.

`make smoke` runs an equivalent of the brief's §7 commands against the running
service to confirm contract compatibility before submission. The shape of the
requests and the responses match; the formatting differs only in client-side
pretty-printing (`python -m json.tool` instead of `jq`) and an optional
`Authorization` header propagation from `MEMORY_AUTH_TOKEN`.

## Tradeoffs

- **No background workers.** Extraction is synchronous on `/turns`. Brief explicitly
  permits this (60s timeout). Simpler, no eventual-consistency surface.
- **Brute-force cosine** instead of a vector index. Fine at the eval's scale; would
  swap to `sqlite-vec` or pgvector at production scale.
- **One SQLite file** instead of separate stores per concern. One commit, one consistency
  boundary, one volume to back up.
- **Rules-first extractor.** Higher precision than pure LLM, no API key required, fast.
  LLM only adds breadth. The risk is that rules miss novel phrasings — mitigated by
  the LLM pass when available.
- **Flat single-package layout.** Eight files in `src/memory/`. Splitting into
  `core/`, `api/`, `db/` would cost more in import boilerplate than it would buy at
  this size.

## Inspiration (originality §11)

The typed-memory architecture, FTS5 + embedding rerank, and supersede-don't-delete
patterns are mine — refined from a personal assistant project I built earlier. The
FastAPI conventions (lifespan, app factory, endpoint-per-resource) are common
boilerplate. No external memory project's API or pipeline was copied.
