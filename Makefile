.PHONY: bootstrap run test eval lint docker-build docker-up docker-down docker-restart smoke clean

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

docker-build:
	docker compose build

docker-up:
	docker compose up -d
	@echo "waiting for /health..."
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
	  curl -sf http://localhost:8080/health >/dev/null && echo "ready" && exit 0; \
	  sleep 1; \
	done; \
	echo "service did not become healthy" && docker compose logs && exit 1

docker-down:
	docker compose down

docker-restart:
	docker compose restart

docker-eval: docker-up
	BASE_URL=http://localhost:8080 PYTHONPATH=src uv run python fixtures/eval.py

# `make smoke` — brief §7 smoke test, byte-for-byte. Requires the service
# up at :8080. If MEMORY_AUTH_TOKEN is set in the environment, the bearer
# header is propagated automatically.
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
