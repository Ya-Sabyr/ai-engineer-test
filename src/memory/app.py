"""FastAPI app — every endpoint, every Pydantic schema, the lifespan, the auth
dependency, and the global exception handlers. One file on purpose.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from memory import __version__
from memory.conf import Settings, get_settings
from memory.extractor import extract
from memory.openai_client import OpenAIHelper, vec_to_blob
from memory.recall import recall
from memory.store import MemoryStore

log = logging.getLogger("memory")


# --------------------------------------------------------------------- schemas


class Message(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["user", "assistant", "tool", "system"]
    content: str
    name: str | None = None


class TurnsRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    session_id: str = Field(..., min_length=1, max_length=200)
    user_id: str | None = Field(None, max_length=200)
    messages: list[Message] = Field(..., min_length=1, max_length=200)
    timestamp: str = Field(..., min_length=1, max_length=64)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("messages")
    @classmethod
    def _at_least_one_with_content(cls, v: list[Message]) -> list[Message]:
        if not any((m.content or "").strip() for m in v):
            raise ValueError("at least one message must have non-empty content")
        return v

    @field_validator("timestamp")
    @classmethod
    def _validate_iso_8601(cls, v: str) -> str:
        # Per the brief, timestamp is "ISO-8601 string". Reject anything that
        # doesn't parse, and canonicalise the trailing Z (which datetime
        # accepts via fromisoformat in 3.11+ but we tolerate explicitly).
        try:
            datetime.fromisoformat(v.replace("Z", "+00:00"))
        except (ValueError, TypeError) as e:
            raise ValueError(f"timestamp must be ISO-8601: {e}") from e
        return v


class TurnsResponse(BaseModel):
    id: str


class RecallRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str = Field(..., max_length=10_000)
    session_id: str = Field(..., min_length=1, max_length=200)
    user_id: str | None = Field(None, max_length=200)
    # When omitted, the endpoint substitutes settings.default_recall_budget.
    # We use None instead of a hardcoded number so MEMORY_DEFAULT_RECALL_BUDGET
    # is actually honored.
    max_tokens: int | None = Field(default=None, ge=1, le=32_000)


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallResponse(BaseModel):
    context: str
    citations: list[Citation]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str = Field(..., max_length=10_000)
    session_id: str | None = Field(None, max_length=200)
    user_id: str | None = Field(None, max_length=200)
    limit: int = Field(default=10, ge=1, le=200)


class SearchResultItem(BaseModel):
    content: str
    score: float
    session_id: str
    timestamp: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    results: list[SearchResultItem]


class MemoryItem(BaseModel):
    id: str
    type: str
    category: str
    key: str | None
    value: str
    summary: str | None
    confidence: float
    source: str
    source_session: str | None
    source_turn: str | None
    created_at: str
    updated_at: str
    supersedes: str | None
    active: bool


class MemoriesResponse(BaseModel):
    memories: list[MemoryItem]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str


# ---------------------------------------------------------------------- auth


async def verify_bearer(
    settings: Annotated[Settings, Depends(get_settings)],
    authorization: str | None = Header(default=None),
) -> None:
    expected = settings.auth_token
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if token != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid bearer token")


# --------------------------------------------------------------- store wiring


def get_store(request: Request) -> MemoryStore:
    return request.app.state.store


def get_helper(request: Request) -> OpenAIHelper:
    return request.app.state.llm


# ------------------------------------------------------------------- lifespan


def _setup_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    _setup_logging(settings)
    store = MemoryStore(settings.database_path)
    await store.open()
    helper = OpenAIHelper(settings)
    app.state.store = store
    app.state.llm = helper
    app.state.settings = settings
    log.info(
        "memory service started",
        extra={
            "db": settings.database_path,
            "chat": helper.chat_enabled,
            "embed": helper.embed_enabled,
        },
    )
    try:
        yield
    finally:
        await store.close()
        log.info("memory service stopped")


# ----------------------------------------------------------------------- app


def create_app() -> FastAPI:
    app = FastAPI(
        title="Memory Service",
        version=__version__,
        lifespan=lifespan,
    )

    # ---- exception handlers (never crash; always JSON 4xx/5xx) ------------
    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError):
        # exc.errors() may carry ctx.error = ValueError(...) (raised from our
        # @field_validator); raw json.dumps would explode. jsonable_encoder
        # walks the structure and stringifies non-serialisable values.
        return JSONResponse(
            # Numeric fallback so the deprecated constant isn't even
            # *evaluated* on FastAPI versions that still emit a warning
            # for it. The wire-level integer is the same.
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            content={"detail": jsonable_encoder(exc.errors())},
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    # ---- /health ----------------------------------------------------------
    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    # ---- /turns -----------------------------------------------------------
    @app.post(
        "/turns",
        response_model=TurnsResponse,
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(verify_bearer)],
    )
    async def post_turns(
        body: TurnsRequest,
        store: Annotated[MemoryStore, Depends(get_store)],
        settings: Annotated[Settings, Depends(get_settings)],
        helper: Annotated[OpenAIHelper, Depends(get_helper)],
    ) -> TurnsResponse:
        # Hard ceiling on payload — protects extraction from runaway content.
        # Sum BOTH message content and the JSON-serialised metadata so a
        # caller can't bypass the limit by stuffing data into `metadata`.
        import json as _json

        total_chars = sum(len(m.content or "") for m in body.messages) + len(
            _json.dumps(body.metadata, ensure_ascii=False)
        )
        if total_chars > settings.max_request_chars:
            raise HTTPException(
                status_code=getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413),
                detail="request body too large",
            )

        messages = [m.model_dump() for m in body.messages]
        turn_id, message_ids = await store.insert_turn(
            session_id=body.session_id,
            user_id=body.user_id,
            timestamp=body.timestamp,
            messages=messages,
            metadata=body.metadata,
        )

        # Embeddings for the new messages (cheap, batched, optional).
        if helper.embed_enabled:
            try:
                vecs = await helper.embed_batch(
                    [m.get("content") or "" for m in messages]
                )
                for mid, vec in zip(message_ids, vecs, strict=True):
                    blob = vec_to_blob(vec)
                    if blob is not None:
                        await store.set_message_embedding(mid, blob)
            except Exception as e:
                log.warning("message embedding failed: %s", e)

        # Synchronous extraction — the eval gives /turns up to 60 seconds.
        try:
            candidates = await extract(
                settings=settings,
                helper=helper,
                user_id=body.user_id,
                session_id=body.session_id,
                messages=messages,
                message_ids=message_ids,
            )
        except Exception as e:  # extraction is best-effort
            log.warning("extraction failed: %s", e)
            candidates = []

        upserted: list[dict[str, Any]] = []
        for c in candidates:
            try:
                row = await store.upsert_memory(
                    user_id=body.user_id,
                    session_id=body.session_id,
                    type=c.get("type", "fact"),
                    category=c.get("category", "general"),
                    key=c.get("key"),
                    value=c["value"],
                    summary=c.get("summary"),
                    confidence=float(c.get("confidence", 0.7)),
                    source=c.get("source", "inferred_rule"),
                    source_turn=turn_id,
                )
                upserted.append(row)
            except Exception as e:
                log.warning("upsert_memory failed: %s", e)

        # Embed any newly-inserted memory rows so recall can rerank by cosine.
        if helper.embed_enabled and upserted:
            try:
                fresh = [m for m in upserted if m.get("outcome") in ("inserted", "superseded")]
                texts = [
                    (m.get("summary") or m.get("value") or "") for m in fresh
                ]
                vecs = await helper.embed_batch(texts)
                for m, vec in zip(fresh, vecs, strict=True):
                    blob = vec_to_blob(vec)
                    if blob is not None:
                        await store.set_memory_embedding(m["id"], blob)
            except Exception as e:
                log.warning("memory embedding failed: %s", e)

        return TurnsResponse(id=turn_id)

    # ---- /recall ----------------------------------------------------------
    @app.post(
        "/recall",
        response_model=RecallResponse,
        dependencies=[Depends(verify_bearer)],
    )
    async def post_recall(
        body: RecallRequest,
        store: Annotated[MemoryStore, Depends(get_store)],
        helper: Annotated[OpenAIHelper, Depends(get_helper)],
        settings: Annotated[Settings, Depends(get_settings)],
    ) -> RecallResponse:
        max_tokens = body.max_tokens or settings.default_recall_budget
        result = await recall(
            store=store,
            helper=helper,
            user_id=body.user_id,
            session_id=body.session_id,
            query=body.query,
            max_tokens=max_tokens,
        )
        return RecallResponse(context=result.context, citations=result.citations)

    # ---- /search ----------------------------------------------------------
    @app.post(
        "/search",
        response_model=SearchResponse,
        dependencies=[Depends(verify_bearer)],
    )
    async def post_search(
        body: SearchRequest,
        store: Annotated[MemoryStore, Depends(get_store)],
    ) -> SearchResponse:
        rows = await store.search_messages(
            query=body.query,
            user_id=body.user_id,
            session_id=body.session_id,
            limit=body.limit,
        )
        results: list[SearchResultItem] = []
        for r in rows:
            try:
                metadata = _parse_json(r.get("turn_metadata") or "{}")
            except Exception:
                metadata = {}
            rank = r.get("rank") or 0.0
            score = max(0.0, 10.0 - float(rank))
            results.append(
                SearchResultItem(
                    content=r["content"],
                    score=round(score, 4),
                    session_id=r["session_id"],
                    timestamp=r.get("turn_timestamp") or r.get("created_at") or "",
                    metadata=metadata,
                )
            )
        return SearchResponse(results=results)

    # ---- /users/{user_id}/memories ---------------------------------------
    @app.get(
        "/users/{user_id}/memories",
        response_model=MemoriesResponse,
        dependencies=[Depends(verify_bearer)],
    )
    async def get_user_memories(
        user_id: Annotated[str, Path(min_length=1, max_length=200)],
        store: Annotated[MemoryStore, Depends(get_store)],
    ) -> MemoriesResponse:
        rows = await store.list_memories(user_id)
        items = [
            MemoryItem(
                id=r["id"],
                type=r["type"],
                category=r["category"],
                key=r["key"],
                value=r["value"],
                summary=r.get("summary"),
                confidence=float(r["confidence"]),
                source=r["source"],
                source_session=r.get("source_session"),
                source_turn=r.get("source_turn"),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                supersedes=r.get("supersedes"),
                active=bool(r["active"]),
            )
            for r in rows
        ]
        return MemoriesResponse(memories=items)

    # ---- DELETE /sessions/{session_id} -----------------------------------
    @app.delete(
        "/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        dependencies=[Depends(verify_bearer)],
    )
    async def delete_session(
        session_id: Annotated[str, Path(min_length=1, max_length=200)],
        store: Annotated[MemoryStore, Depends(get_store)],
    ) -> None:
        await store.delete_session(session_id)
        return None

    # ---- DELETE /users/{user_id} -----------------------------------------
    @app.delete(
        "/users/{user_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        dependencies=[Depends(verify_bearer)],
    )
    async def delete_user(
        user_id: Annotated[str, Path(min_length=1, max_length=200)],
        store: Annotated[MemoryStore, Depends(get_store)],
    ) -> None:
        await store.delete_user(user_id)
        return None

    return app


def _parse_json(text: str) -> Any:
    import json as _json

    return _json.loads(text)


app = create_app()
