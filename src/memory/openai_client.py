"""OpenAI / Azure OpenAI client wrapper. Optional — short-circuits when no
API key is configured.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import OrderedDict
from typing import Any

import numpy as np

from memory.conf import Settings

log = logging.getLogger("memory.openai")

_EMBED_CACHE_MAX = 1024


class _LRU:
    def __init__(self, max_size: int):
        self._d: OrderedDict[str, np.ndarray] = OrderedDict()
        self._max = max_size

    def get(self, k: str) -> np.ndarray | None:
        if k in self._d:
            self._d.move_to_end(k)
            return self._d[k]
        return None

    def put(self, k: str, v: np.ndarray) -> None:
        self._d[k] = v
        self._d.move_to_end(k)
        while len(self._d) > self._max:
            self._d.popitem(last=False)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def _strip_code_fence(raw: str) -> str:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        nl = raw.find("\n")
        if nl != -1:
            raw = raw[nl + 1 :]
        if raw.endswith("```"):
            raw = raw[:-3]
    return raw.strip()


def parse_json_loose(raw: str) -> Any | None:
    cleaned = _strip_code_fence(raw)
    if not cleaned:
        return None
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for opener, closer in (("{", "}"), ("[", "]")):
            i = cleaned.find(opener)
            j = cleaned.rfind(closer)
            if i != -1 and j != -1 and j > i:
                try:
                    return json.loads(cleaned[i : j + 1])
                except json.JSONDecodeError:
                    pass
        return None


class OpenAIHelper:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = None
        self.embed_cache = _LRU(_EMBED_CACHE_MAX)
        if settings.openai_api_key:
            try:
                if settings.azure_endpoint:
                    from openai import AsyncAzureOpenAI

                    self.client = AsyncAzureOpenAI(
                        api_key=settings.openai_api_key,
                        azure_endpoint=settings.azure_endpoint,
                        api_version=settings.azure_api_version or "2024-10-21",
                        timeout=20.0,
                        max_retries=2,
                    )
                    log.info(
                        "OpenAI client = Azure (%s, api-version=%s)",
                        settings.azure_endpoint,
                        settings.azure_api_version or "default",
                    )
                else:
                    from openai import AsyncOpenAI

                    self.client = AsyncOpenAI(
                        api_key=settings.openai_api_key,
                        timeout=20.0,
                        max_retries=2,
                    )
                    log.info("OpenAI client = OpenAI")
            except Exception as e:
                log.warning("OpenAI client init failed; running without LLM: %s", e)
                self.client = None

    @property
    def chat_enabled(self) -> bool:
        return self.client is not None

    @property
    def embed_enabled(self) -> bool:
        return self.client is not None and bool(self.settings.embedding_model)

    async def chat_json(
        self,
        *,
        system: str,
        user: str,
        max_completion_tokens: int = 2000,
    ) -> Any | None:
        if not self.chat_enabled:
            return None
        try:
            resp = await self.client.chat.completions.create(
                model=self.settings.extraction_model,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_completion_tokens=max_completion_tokens,
                temperature=0.0,
            )
        except Exception as e:
            log.warning("chat_json failed: %s", e)
            return None
        content = (resp.choices[0].message.content or "") if resp.choices else ""
        return parse_json_loose(content)

    async def embed_one(self, text: str) -> np.ndarray | None:
        if not self.embed_enabled or not text:
            return None
        key = _hash(text)
        cached = self.embed_cache.get(key)
        if cached is not None:
            return cached
        try:
            resp = await self.client.embeddings.create(
                model=self.settings.embedding_model,
                input=[text],
            )
            vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
        except Exception as e:
            log.warning("embed_one failed: %s", e)
            return None
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        self.embed_cache.put(key, vec)
        return vec

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray | None]:
        if not self.embed_enabled:
            return [None] * len(texts)
        results: list[np.ndarray | None] = [None] * len(texts)
        to_fetch_idx: list[int] = []
        to_fetch_text: list[str] = []
        for i, t in enumerate(texts):
            if not t:
                continue
            cached = self.embed_cache.get(_hash(t))
            if cached is not None:
                results[i] = cached
            else:
                to_fetch_idx.append(i)
                to_fetch_text.append(t)
        if to_fetch_text:
            try:
                resp = await self.client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=to_fetch_text,
                )
                for j, datum in enumerate(resp.data):
                    vec = np.asarray(datum.embedding, dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vec = vec / norm
                    self.embed_cache.put(_hash(to_fetch_text[j]), vec)
                    results[to_fetch_idx[j]] = vec
            except Exception as e:
                log.warning("embed_batch failed (fallback per-text): %s", e)
                for j, t in enumerate(to_fetch_text):
                    results[to_fetch_idx[j]] = await self.embed_one(t)
        return results


def vec_to_blob(v: np.ndarray | None) -> bytes | None:
    if v is None:
        return None
    return np.asarray(v, dtype=np.float32).tobytes()


def blob_to_vec(b: bytes | None) -> np.ndarray | None:
    if b is None:
        return None
    return np.frombuffer(b, dtype=np.float32)
