"""Second-stage reranking with a cross-encoder (decision 0015).

The embedding model (a bi-encoder) turns the query and each caption into vectors separately, which is
fast but compares them only through one vector each. A cross-encoder reads the query and one caption
together and outputs a relevance score, so details can interact ("two black cars and a white car" vs
"a black sedan"). It costs one model call per (query, caption) pair, so it only rescores the vector
search's top_n raw candidates; collapsing repeats happens afterwards.

Models are served by vLLM over HTTP (`/v1/score`), like every other model in this project:

    vllm serve Qwen/Qwen3-Reranker-0.6B --runner pooling --port 8002 \\
        --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'

Formats (index.rerank.models.<id>.format):
- qwen3: Qwen3-Reranker's own prompt, a yes/no judgement with an instruction. vLLM ships no template for it,
  so the full prompt is built here, exactly once: query side = system + <Instruct> + <Query>, caption side
  = <Document> + the assistant prefix. The score is P(yes).
- plain: the (query, caption) pair as is (bge-reranker).

Scores are cached in Postgres (rerank_cache) by model and a hash of the exact two texts sent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.error
import urllib.request
from dataclasses import replace

from anveshan.config import RerankModelSettings, Settings

log = logging.getLogger("anveshan.index.rerank")

QWEN3_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
                'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class RerankerUnavailable(RuntimeError):
    pass


def format_pair(cfg: RerankModelSettings, query: str, docs: list[str],
                instruction: str | None = None) -> tuple[str, list[str]]:
    """The exact texts sent to /score for one query and its candidate captions."""
    if cfg.format == "plain":
        return query, list(docs)
    instr = instruction if instruction is not None else cfg.instruction
    return (f"{QWEN3_PREFIX}<Instruct>: {instr}\n<Query>: {query}\n",
            [f"<Document>: {d}{QWEN3_SUFFIX}" for d in docs])


class Reranker:
    def __init__(self, model_id: str, cfg: RerankModelSettings, conn=None, instruction: str | None = None):
        self.model_id, self.cfg, self.conn, self.instruction = model_id, cfg, conn, instruction
        self.calls = self.cached = 0
        self._checked = False

    def _post(self, text_1: str, text_2: list[str]) -> list[float]:
        body = json.dumps({"model": self.cfg.name, "text_1": text_1, "text_2": text_2}).encode()
        req = urllib.request.Request(self.cfg.base_url.rstrip("/") + "/score", body,
                                     {"Content-Type": "application/json"})
        try:
            out = json.loads(urllib.request.urlopen(req, timeout=self.cfg.timeout_s).read())
        except (urllib.error.URLError, ConnectionError) as e:
            raise RerankerUnavailable(
                f"reranker {self.model_id}: no server at {self.cfg.base_url} ({e}). Start {self.cfg.name} there "
                "(see anveshan.index.rerank), or search with --no-rerank") from None
        scores = [0.0] * len(text_2)
        for d in out["data"]:
            scores[d["index"]] = float(d["score"])
        return scores

    def _key(self, text_1: str, text_2: str) -> str:
        return hashlib.sha256(json.dumps([self.cfg.name, text_1, text_2]).encode()).hexdigest()

    def score(self, query: str, docs: list[str]) -> list[float]:
        """Relevance of each caption to the query (higher = more relevant)."""
        if not docs:
            return []
        t1, t2 = format_pair(self.cfg, query, docs, self.instruction)
        keys = [self._key(t1, d) for d in t2]
        have: dict[str, float] = {}
        if self.conn is not None:
            have = dict(self.conn.execute("SELECT input_sha256, score FROM rerank_cache WHERE model_id = %s "
                                          "AND input_sha256 = ANY(%s)", (self.model_id, list(set(keys)))).fetchall())
        text_of = dict(zip(keys, t2, strict=True))
        uniq = list(text_of)
        need = [k for k in uniq if k not in have]
        for b in range(0, len(need), self.cfg.batch_size):
            batch = need[b:b + self.cfg.batch_size]
            got = self._post(t1, [text_of[k] for k in batch])
            self.calls += len(batch)
            have.update(zip(batch, got, strict=True))
            if self.conn is not None:
                with self.conn.transaction(), self.conn.cursor() as cur:
                    cur.executemany("INSERT INTO rerank_cache (model_id, input_sha256, score) VALUES (%s, %s, %s) "
                                    "ON CONFLICT DO NOTHING", [(self.model_id, k, have[k]) for k in batch])
        self.cached += len(uniq) - len(need)
        return [float(have[k]) for k in keys]


def make_reranker(s: Settings, conn=None, model_id: str | None = None, instruction: str | None = None) -> Reranker:
    r = s.index.rerank
    if r is None:
        raise SystemExit("no index.rerank section in the config")
    model_id = model_id or r.model
    if model_id not in r.models:
        raise SystemExit(f"no reranker {model_id!r} in index.rerank.models ({sorted(r.models)})")
    return Reranker(model_id, r.models[model_id], conn, instruction)


def default_reranker(s: Settings, conn, rerank: bool | None) -> Reranker | None:
    """The reranker a command should use: --rerank / --no-rerank, else index.rerank.enabled."""
    on = (s.index.rerank is not None and s.index.rerank.enabled) if rerank is None else rerank
    return make_reranker(s, conn) if on else None


def rerank_hits(hits: list, scores: list[float], top_n: int) -> list:
    """The first top_n hits reordered by reranker score (ties: vector score, then key), each with its
    rerank_score set; hits below top_n keep their vector order after them."""
    head = [replace(h, rerank_score=sc) for h, sc in zip(hits[:top_n], scores, strict=True)]
    head.sort(key=lambda h: (-h.rerank_score, -h.score, h.event_key))
    return head + list(hits[top_n:])
