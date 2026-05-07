.PHONY: bootstrap run test lint format eval eval-hard eval-all smoke clean

bootstrap:
	uv sync

run:
	MEMORY_DATABASE_PATH=./data/memory.db PYTHONPATH=src uv run uvicorn memory.app:app --reload --host 0.0.0.0 --port 8080

test:
	PYTHONPATH=src uv run pytest

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

eval:
	PYTHONPATH=src uv run python fixtures/eval.py

# `make eval-hard` — run the harder fixture (long context, sarcasm, third-party
# facts, hypotheticals, multi-step fact evolution, opinion arcs).
eval-hard:
	EVAL_CONVERSATIONS=fixtures/conversations_hard.jsonl \
	EVAL_PROBES=fixtures/recall_probes_hard.json \
	EVAL_LAST=fixtures/eval_hard.last.json \
	PYTHONPATH=src uv run python fixtures/eval.py

# `make eval-all` — run both fixture sets back-to-back.
eval-all: eval eval-hard

# `make smoke` — brief §7 smoke test against whatever is on localhost:8080.
# Bring up the service yourself first (`docker compose up -d` per the brief,
# or `make run` for the local dev path). MEMORY_AUTH_TOKEN, if set, is
# propagated as a Bearer header.
AUTH_HEADER := $(if $(MEMORY_AUTH_TOKEN),-H "Authorization: Bearer $(MEMORY_AUTH_TOKEN)",)

smoke:
	@echo "== /health =="
	@curl -s http://localhost:8080/health | python -m json.tool
	@echo "== POST /turns =="
	@curl -s -X POST http://localhost:8080/turns \
	  -H 'Content-Type: application/json' $(AUTH_HEADER) \
	  -d '{"session_id":"smoke-1","user_id":"user-1","messages":[{"role":"user","content":"I just moved to Berlin from NYC last month. Loving it so far."},{"role":"assistant","content":"That sounds exciting! Berlin is a great city. How are you settling in?"}],"timestamp":"2025-03-15T10:30:00Z","metadata":{}}' \
	  | python -m json.tool
	@echo "== POST /recall =="
	@curl -s -X POST http://localhost:8080/recall \
	  -H 'Content-Type: application/json' $(AUTH_HEADER) \
	  -d '{"query":"Where does this user live?","session_id":"smoke-2","user_id":"user-1","max_tokens":512}' \
	  | python -m json.tool
	@echo "== GET /users/user-1/memories =="
	@curl -s $(AUTH_HEADER) http://localhost:8080/users/user-1/memories | python -m json.tool

clean:
	rm -rf data .pytest_cache .ruff_cache __pycache__ src/memory/__pycache__ tests/__pycache__
