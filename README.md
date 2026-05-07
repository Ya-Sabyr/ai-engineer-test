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
# eval is now pointed at http://localhost:8080
```

Or via the Makefile:

```bash
make docker-up          # build, run, wait for /health
make smoke              # brief §7 byte-for-byte smoke test
make docker-eval        # full self-eval against the running container
```

Environment variables are documented in `.env.example`. **None are required** —
the service runs without an `OPENAI_API_KEY` using deterministic rule-based
extraction and FTS-only recall. With a key, an LLM extraction pass and embedding
rerank are added (see §"Failure modes" for the degradation contract).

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
                │  │         │ │  + FTS5  │ │ + FTS5 │ │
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
| `make test` | pytest — full unit suite |
| `make eval` | run `fixtures/eval.py` against `BASE_URL` (default `localhost:8080`) |
| `make docker-up` | build + start via docker compose, wait for `/health` |
| `make smoke` | brief §7 byte-for-byte smoke test against `localhost:8080` |
| `make docker-eval` | `docker-up` + run the full eval |
| `make docker-down` | stop, keep the volume |
| `make lint` | `ruff check src tests` |

## Why SQLite

- Zero ops, single file, persistence trivial via Docker volume.
- FTS5 is excellent for keyword matches and supports BM25.
- Embeddings as BLOB + brute-force cosine in Python is fine at this scale.
- WAL mode handles the eval's concurrency.
- Postgres+pgvector adds operational surface (extra container, wait-for-ready) without
  retrieval benefits at the eval's scale.

## Extraction pipeline

1. Persist `turns` row + N `messages` rows (FTS triggers fire).
2. Optional embedding for new messages (skipped without API key).
3. Rules pass — regex/templates for high-precision facts (location, employment,
   pets, preferences, dietary, allergies, corrections, temporal markers).
4. Optional LLM pass — `gpt-4o-mini` JSON mode, structured candidates with
   `{type, category, key, value, summary, confidence, evidence_message_ids,
   supersedes_hint}`. Code-fence-tolerant parsing.
5. Consolidation — same `(user_id, category, key)` with same value → confirm
   (bump confidence). Different value → INSERT new with `supersedes=old.id`,
   set `old.active=0`. History is preserved, never deleted.

What is intentionally not extracted: one-off plans, sarcasm, transient wishes,
emotional outbursts. The LLM prompt explicitly says so.

## Recall strategy

`/recall` returns a formatted context block under `max_tokens`. Pipeline:

1. **Analyze** the query: detect intent (factual/temporal/preference/opinion/open),
   pull entities, optionally decompose into sub-queries (multi-hop support).
2. **Candidate gen** for the user_id (cross-session by default; see §"Cross-session"):
   all active memories, memory FTS hits, message FTS hits, optional embedding rerank.
3. **Score blend**:
   - +3.0 active memory · +2.0 intent-category match · +1.5 FTS hit
   - +1.5 × cosine · +1.0 same session · +0.5 recency
   - −2.0 if superseded (kept anyway for temporal queries)
   - +1.0 if candidate hits *all* sub-queries (multi-hop boost)
4. **Threshold** at 1.5 → cold/off-topic queries return `{"context": "", "citations": []}`.
5. **Assemble** under `max_tokens` with tiktoken (cl100k_base, 50-token buffer):
   - `## Known facts about this user` — active memory bullets, supersession noted inline
   - `## Past facts (superseded)` — only if the query asked for history
   - `## Relevant from recent conversations` — top message snippets
6. **Citations** for every bullet → `{turn_id, score, snippet}`.

### Priority under tight budget

Order: active structured facts ▶ query-relevant memories ▶ supersession history (if
asked) ▶ recent conversation snippets. The reasoning: the agent needs current truth
about the user before it needs episodic recall. This is the design call the brief
asks us to defend.

## Fact evolution

Stripe → Notion (employment), NYC → Berlin (location), Vim → VS Code (preference)
all produce a new active memory + the old one set `active=0` with `supersedes`
chained. `/users/{user_id}/memories` exposes the full chain.

**Opinion arcs** (the harder variant from the brief): when the LLM tags a candidate
as `supersedes_hint=refines` rather than `contradicts`, both the old and new entries
remain active and recall folds them into a single arc bullet
(`"Opinion on TypeScript: love → mixed → contextual"`). This is partial — full arc
detection on free-form text is hard and not the bar for a 2-day MVP.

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

`make smoke` runs the brief's §7 commands byte-for-byte against the running service
to confirm contract compatibility before submission.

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
