"""Text embeddings for the event index (decision 0012).

    emb = make_embedder(settings, "bge-large")
    docs = emb.embed_documents(texts)        # (n, dim), length 1, no instruction
    q = emb.embed_queries(["a man steals a bag"])   # instruction prepended exactly once, here

Providers (index.models.<id>.provider):
- fastembed: ONNX on CPU. fastembed 0.10's `query_embed` is plain `embed` (no prefix is added), so we
  always call `embed` and add the query instruction ourselves; providers never see an un-prefixed query.
- openai_http: an OpenAI-compatible /v1/embeddings server (e.g. vLLM serving Qwen3-Embedding), started
  separately. If it isn't running, the first call fails with a message saying so.

Every vector is normalised to length 1 and checked against the model's `dim`, so cosine similarity
is the dot product. `CachedEmbedder` stores vectors in Postgres by (model, kind, sha256 of the exact
text sent), so rebuilding with unchanged captions calls no model.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np

from anveshan.config import EmbeddingModelSettings, Settings

log = logging.getLogger("anveshan.index.embed")


@dataclass(frozen=True)
class QueryVector:
    """A query embedding that remembers its model: search refuses to compare it with another model's vectors."""

    model_id: str
    values: np.ndarray


def as_array(v) -> np.ndarray:
    """A stored vector as float32 numpy (the pgvector adapter returns `Vector` for an untyped column)."""
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, dtype=np.float32)


def normalise(x: np.ndarray, dim: int, model_id: str) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != dim:
        raise ValueError(f"{model_id}: expected vectors of size {dim}, got shape {x.shape}")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if (n == 0).any():
        raise ValueError(f"{model_id}: zero-length embedding")
    return x / n


class Embedder:
    """Base class: subclasses implement `_encode(texts)` on texts that are already final."""

    def __init__(self, model_id: str, cfg: EmbeddingModelSettings):
        self.model_id, self.cfg = model_id, cfg

    def _encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def query_text(self, text: str) -> str:
        """The exact text the model sees for a query (instruction + query)."""
        return self.cfg.query_instruction + text

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.cfg.dim), dtype=np.float32)
        return normalise(self._encode(list(texts)), self.cfg.dim, self.model_id)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode([self.query_text(t) for t in texts])

    def query_vector(self, text: str) -> QueryVector:
        return QueryVector(self.model_id, self.embed_queries([text])[0])


class FastEmbedEmbedder(Embedder):
    def __init__(self, model_id: str, cfg: EmbeddingModelSettings, cache_dir):
        super().__init__(model_id, cfg)
        from fastembed import TextEmbedding

        self._model = TextEmbedding(cfg.name, cache_dir=str(cache_dir))

    def _encode(self, texts: list[str]) -> np.ndarray:
        # `embed`, never `query_embed`: the instruction is already in `texts` when it should be.
        return np.stack(list(self._model.embed(texts, batch_size=self.cfg.batch_size)))


class OpenAIHttpEmbedder(Embedder):
    def __init__(self, model_id: str, cfg: EmbeddingModelSettings):
        super().__init__(model_id, cfg)
        from openai import OpenAI

        self._client = OpenAI(base_url=cfg.base_url, api_key="EMPTY", timeout=cfg.timeout_s, max_retries=1)
        self._checked = False

    def _check_server(self) -> None:
        import openai

        try:
            served = [m.id for m in self._client.models.list()]
        except openai.APIConnectionError:
            raise SystemExit(f"{self.model_id}: no embedding server at {self.cfg.base_url}. Start "
                             f"{self.cfg.name} there (serving env), or pick another model.") from None
        if self.cfg.name not in served:
            raise SystemExit(f"{self.model_id}: server at {self.cfg.base_url} serves {served}, not {self.cfg.name}")
        self._checked = True

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not self._checked:
            self._check_server()
        out = []
        for i in range(0, len(texts), self.cfg.batch_size):
            r = self._client.embeddings.create(model=self.cfg.name, input=texts[i:i + self.cfg.batch_size])
            out.extend(d.embedding for d in sorted(r.data, key=lambda d: d.index))
        return np.asarray(out, dtype=np.float32)


def make_embedder(s: Settings, model_id: str | None = None) -> Embedder:
    model_id = model_id or s.index.default_model
    if model_id not in s.index.models:
        raise SystemExit(f"no embedding model {model_id!r} in index.models ({sorted(s.index.models)})")
    cfg = s.index.models[model_id]
    if cfg.provider == "fastembed":
        return FastEmbedEmbedder(model_id, cfg, s.paths.embedding_models)
    return OpenAIHttpEmbedder(model_id, cfg)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class CachedEmbedder(Embedder):
    """Wraps an embedder with the Postgres embedding_cache; only texts never seen before reach the model.
    The key hashes the exact text sent (instruction included), so changing the instruction re-embeds."""

    def __init__(self, inner: Embedder, conn):
        super().__init__(inner.model_id, inner.cfg)
        self.inner, self.conn = inner, conn
        self.hits = self.misses = 0

    def _cached(self, kind: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.cfg.dim), dtype=np.float32)
        keys = [text_sha256(t) for t in texts]
        rows = self.conn.execute(
            "SELECT text_sha256, embedding FROM embedding_cache WHERE model_id = %s AND kind = %s "
            "AND text_sha256 = ANY(%s)", (self.model_id, kind, list(set(keys)))).fetchall()
        have = {k: as_array(v) for k, v in rows}
        todo = list(dict.fromkeys(t for t, k in zip(texts, keys) if k not in have))
        if todo:
            new = self.inner.encode(todo)
            with self.conn.transaction(), self.conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO embedding_cache (model_id, kind, text_sha256, embedding) VALUES (%s, %s, %s, %s) "
                    "ON CONFLICT DO NOTHING", [(self.model_id, kind, text_sha256(t), v) for t, v in zip(todo, new)])
            have.update({text_sha256(t): v for t, v in zip(todo, new)})
        self.misses += len(todo)
        self.hits += len(set(keys)) - len(todo)
        return normalise(np.stack([have[k] for k in keys]), self.cfg.dim, self.model_id)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._cached("doc", list(texts))

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._cached("query", [self.inner.query_text(t) for t in texts])
