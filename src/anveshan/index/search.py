"""Search the event index (Stage 4 Part D). The Stage 5 `search_events` tool wraps `search`.

    hits = search(conn, s, embedder.query_vector("a man breaks a car window"), caption_tag="gemini-3.8-flash",
                  video_id=None, t_range=None, window_set="gated", k=5, collapse=True, method="flat")

Vector methods (index.search.method):
- flat: exact. Index scans are switched off for the query, so Postgres compares the query with every
  candidate row (Seq Scan + Sort); it can never silently use an approximate index.
- Each ANN method has its own distance operator (hnsw: cosine <=>, ivf: inner product <#>, equal ranking
  on unit vectors), so a query can only reach its own method's index (anveshan.index.db.METHOD_OPCLASS).
- ivf / hnsw: sequential scans are switched off, so the query must use that model's partial ANN index
  and can never silently fall back to a full scan. Filters are applied to what the index returns, which
  can leave fewer than k rows; pgvector's iterative scan (index.search.iterative_scan) keeps reading the
  index until LIMIT rows pass the filters.
All settings are `SET LOCAL`, so they last for one transaction only.

Every vector query filters on the query vector's own model (QueryVector carries it), so vectors of
different models are never compared, even when both have the same size.

Collapse: each group (repeats of one event across overlapping windows, see anveshan.index.grouping) is
shown once, as its best-scoring event with that event's own window. Collapsing happens before cutting
to k, so the caller still gets k different results when that many exist.

Reranking (decision 0015): with a reranker, the top index.rerank.top_n raw candidates are rescored by a
cross-encoder before collapsing (anveshan.index.rerank).

Keyword and hybrid (comparison only): Postgres full-text search, matching ANY query word, ranked by
ts_rank_cd (term frequency and proximity; no IDF, so this is not BM25), and reciprocal-rank fusion of
the keyword and flat vector rankings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from anveshan.config import Settings
from anveshan.index.db import METHOD_OPERATOR, ann_index_name, vector_expr
from anveshan.index.embed import QueryVector

WindowSet = Literal["gated", "all"]
SCHEMA_TS_CONFIG = "english"  # the language of events.tsv in schema.sql


@dataclass(frozen=True)
class Hit:
    event_key: str
    video_id: str
    window_idx: int
    start_s: float
    end_s: float
    text: str
    score: float  # cosine similarity (vector), ts_rank_cd (keyword) or RRF score (hybrid)
    group_id: str | None
    n_collapsed: int = 0  # other events of this hit's group that match the filters (shown once, as this hit)
    rerank_score: float | None = None  # cross-encoder relevance when reranked (anveshan.index.rerank), else None


# ---------------------------------------------------------------- SQL pieces


def _filters(s: Settings, caption_tag: str, video_id: str | None, t_range: tuple[float, float] | None,
             window_set: WindowSet) -> tuple[str, dict]:
    from anveshan.index.build import caption_grid

    if window_set not in ("gated", "all"):
        raise ValueError(f"window_set must be 'gated' or 'all', got {window_set!r}")
    sql = ["e.caption_tag = %(tag)s", "e.grid = %(grid)s"]
    p = {"tag": caption_tag, "grid": caption_grid(s), "ws": window_set}
    if window_set == "gated":
        sql.append("e.gate_kept")
    if video_id is not None:
        sql.append("e.video_id = %(video)s")
        p["video"] = video_id
    if t_range is not None:
        t0, t1 = t_range
        if t1 <= t0:
            raise ValueError(f"t_range end must be after start, got {t_range}")
        sql.append("e.end_s > %(t0)s AND e.start_s < %(t1)s")  # the event's window overlaps the range
        p.update(t0=float(t0), t1=float(t1))
    return " AND ".join(sql), p


COLS = "e.event_key, e.video_id, e.window_idx, e.start_s, e.end_s, e.text"


def vector_sql(s: Settings, qv: QueryVector, where: str, method: str) -> str:
    dim = s.index.models[qv.model_id].dim
    op = METHOD_OPERATOR[method]
    dist = f"{vector_expr(dim, 'x.embedding')} {op} %(q)s::vector({dim})"
    # <=> is cosine distance (1 - cos); <#> is the negative inner product (-cos on unit vectors).
    score = f"1 - ({dist})" if op == "<=>" else f"-({dist})"
    # ANN indexes can only serve ORDER BY <distance>; flat adds the key as a tie-break for determinism.
    order = dist if method != "flat" else f"{dist}, e.event_key"
    return (f"SELECT {COLS}, {score} AS score, g.group_id "
            "FROM event_embeddings x JOIN events e ON e.event_key = x.event_key "
            "LEFT JOIN event_groups g ON g.event_key = x.event_key AND g.model_id = x.model_id "
            "AND g.window_set = %(ws)s "
            f"WHERE x.model_id = %(model)s AND {where} ORDER BY {order} LIMIT %(n)s")


def keyword_sql(where: str, model_id: str) -> str:
    # plainto_tsquery joins the words with & (all words); turning & into | matches ANY word.
    return (f"SELECT {COLS}, ts_rank_cd(e.tsv, t.q) AS score, g.group_id "
            "FROM events e CROSS JOIN (SELECT replace(plainto_tsquery(%(ts)s, %(text)s)::text, '&', '|')::tsquery AS q) t "
            "LEFT JOIN event_groups g ON g.event_key = e.event_key AND g.model_id = %(model)s "
            "AND g.window_set = %(ws)s "
            f"WHERE e.tsv @@ t.q AND {where} ORDER BY score DESC, e.event_key LIMIT %(n)s")


def set_method(conn, s: Settings, method: str, iterative_scan: str | None = None) -> None:
    """SET LOCAL the planner settings of one vector method (call inside a transaction)."""
    sc = s.index.search
    it = iterative_scan or sc.iterative_scan
    if method == "flat":
        conn.execute("SET LOCAL enable_indexscan = off")
        conn.execute("SET LOCAL enable_bitmapscan = off")
    elif method in ("hnsw", "ivf"):
        # No full scan and no sort: the only way left to return rows in distance order is the ANN index.
        # (With only seqscan off, a selective filter made Postgres read that video's rows through a B-tree
        # index and sort them exactly: a silent fallback that check_plan catches.)
        conn.execute("SET LOCAL enable_seqscan = off")
        conn.execute("SET LOCAL enable_sort = off")
    if method == "hnsw":
        conn.execute(f"SET LOCAL hnsw.ef_search = {int(sc.hnsw.ef_search)}")
        conn.execute(f"SET LOCAL hnsw.iterative_scan = {it}")
        conn.execute(f"SET LOCAL hnsw.max_scan_tuples = {int(sc.max_scan_tuples)}")
    elif method == "ivf":
        conn.execute(f"SET LOCAL ivfflat.probes = {int(sc.ivf.probes)}")
        # ivfflat has no strict order: any iterative scan is relaxed
        conn.execute(f"SET LOCAL ivfflat.iterative_scan = {'off' if it == 'off' else 'relaxed_order'}")
        conn.execute(f"SET LOCAL ivfflat.max_probes = {int(sc.ivf.lists)}")
    elif method != "flat":
        raise ValueError(f"unknown vector method {method!r}")


def _rows(cur_rows) -> list[Hit]:
    return [Hit(r[0], r[1], r[2], r[3], r[4], r[5], float(r[6]), r[7]) for r in cur_rows]


def _check_model(s: Settings, qv: QueryVector, model_id: str | None) -> str:
    if model_id is not None and model_id != qv.model_id:
        raise ValueError(f"query vector is from {qv.model_id!r} but the search asks for {model_id!r}: "
                         "vectors of different models can't be compared")
    if qv.model_id not in s.index.models:
        raise ValueError(f"unknown embedding model {qv.model_id!r}")
    if qv.values.shape != (s.index.models[qv.model_id].dim,):
        raise ValueError(f"query vector has shape {qv.values.shape}, model {qv.model_id} has "
                         f"{s.index.models[qv.model_id].dim}")
    return qv.model_id


def vector_candidates(conn, s: Settings, qv: QueryVector, n: int, *, caption_tag: str, video_id=None,
                      t_range=None, window_set: WindowSet = "gated", method: str | None = None,
                      iterative_scan: str | None = None, model_id: str | None = None) -> list[Hit]:
    """Top-n raw (uncollapsed) events by cosine similarity."""
    model = _check_model(s, qv, model_id)
    method = method or s.index.search.method
    where, p = _filters(s, caption_tag, video_id, t_range, window_set)
    with conn.transaction():
        set_method(conn, s, method, iterative_scan)
        rows = conn.execute(vector_sql(s, qv, where, method), {**p, "q": qv.values, "model": model, "n": n}).fetchall()
    # relaxed_order iterative scans may return rows slightly out of order: re-sort (score, then key)
    return sorted(_rows(rows), key=lambda h: (-h.score, h.event_key))


def keyword_candidates(conn, s: Settings, text: str, n: int, *, caption_tag: str, model_id: str | None = None,
                       video_id=None, t_range=None, window_set: WindowSet = "gated") -> list[Hit]:
    """Top-n raw events by full-text rank. model_id only picks whose groups are attached."""
    if s.index.keyword.ts_config != SCHEMA_TS_CONFIG:
        raise ValueError(f"index.keyword.ts_config must be {SCHEMA_TS_CONFIG!r} (events.tsv is built with it)")
    where, p = _filters(s, caption_tag, video_id, t_range, window_set)
    rows = conn.execute(keyword_sql(where, model_id or s.index.default_model),
                        {**p, "ts": s.index.keyword.ts_config, "text": text,
                         "model": model_id or s.index.default_model, "n": n}).fetchall()
    return _rows(rows)


def rrf(rankings: list[list[Hit]], k: int) -> list[Hit]:
    """Reciprocal-rank fusion: score = sum over rankings of 1 / (k + rank), rank from 1."""
    score: dict[str, float] = {}
    first: dict[str, Hit] = {}
    for ranking in rankings:
        for r, h in enumerate(ranking, start=1):
            score[h.event_key] = score.get(h.event_key, 0.0) + 1.0 / (k + r)
            first.setdefault(h.event_key, h)
    order = sorted(score, key=lambda key: (-score[key], key))
    return [Hit(**{**first[key].__dict__, "score": score[key]}) for key in order]


def collapse_hits(hits: list[Hit], k: int) -> list[Hit]:
    """First (best) hit of each group, in ranking order, cut to k. Needs groups on every hit."""
    if any(h.group_id is None for h in hits):
        raise ValueError("collapse needs groups, and some hits have none: build the index with this model's "
                         "group_min_similarity set, or search with collapse off")
    seen, out = set(), []
    for h in hits:
        if h.group_id not in seen:
            seen.add(h.group_id)
            out.append(h)
            if len(out) == k:
                break
    return out


def _with_group_counts(conn, s: Settings, hits: list[Hit], model_id: str, where: str, p: dict) -> list[Hit]:
    if not hits:
        return hits
    rows = conn.execute(f"SELECT g.group_id, count(*) FROM event_groups g JOIN events e ON e.event_key = g.event_key "
                        f"WHERE g.model_id = %(model)s AND g.window_set = %(ws)s AND g.group_id = ANY(%(gids)s) "
                        f"AND {where} GROUP BY 1", {**p, "model": model_id, "gids": [h.group_id for h in hits]})
    n = dict(rows.fetchall())
    return [Hit(**{**h.__dict__, "n_collapsed": n.get(h.group_id, 1) - 1}) for h in hits]


def search(conn, s: Settings, qv: QueryVector, *, caption_tag: str, video_id: str | None = None,
           t_range: tuple[float, float] | None = None, window_set: WindowSet = "gated", k: int | None = None,
           collapse: bool = True, method: str | None = None, model_id: str | None = None,
           reranker=None, query_text: str | None = None) -> list[Hit]:
    """Vector search: the top k events (or groups, with collapse) for a query vector.

    With a reranker (anveshan.index.rerank.Reranker), the first index.rerank.top_n raw candidates are
    rescored by it from `query_text` (the same text the query vector was made from) before collapsing."""
    k = k or s.index.search.k
    if reranker is not None and not query_text:
        raise ValueError("reranking needs query_text")
    top_n = s.index.rerank.top_n if reranker is not None else 0
    kw = {"caption_tag": caption_tag, "video_id": video_id, "t_range": t_range, "window_set": window_set,
          "method": method, "model_id": model_id}

    def ordered(cands: list[Hit]) -> list[Hit]:
        if reranker is None:
            return cands
        from anveshan.index.rerank import rerank_hits

        return rerank_hits(cands, reranker.score(query_text, [h.text for h in cands[:top_n]]), top_n)

    if not collapse:
        return ordered(vector_candidates(conn, s, qv, max(k, top_n), **kw))[:k]
    n = max(k * s.index.search.candidate_multiplier, top_n)
    while True:
        cands = vector_candidates(conn, s, qv, n, **kw)
        out = collapse_hits(ordered(cands), k)  # reranker scores are cached, so a second pass is free
        if len(out) == k or len(cands) < n:
            break
        n *= 2
    where, p = _filters(s, caption_tag, video_id, t_range, window_set)
    return _with_group_counts(conn, s, out, qv.model_id, where, p)


def search_keyword(conn, s: Settings, text: str, *, caption_tag: str, k: int | None = None, collapse: bool = True,
                   model_id: str | None = None, **filters) -> list[Hit]:
    k = k or s.index.search.k
    model_id = model_id or s.index.default_model
    cands = keyword_candidates(conn, s, text, s.index.keyword.candidates, caption_tag=caption_tag,
                               model_id=model_id, **filters)
    return collapse_hits(cands, k) if collapse else cands[:k]


def search_hybrid(conn, s: Settings, text: str, qv: QueryVector, *, caption_tag: str, k: int | None = None,
                  collapse: bool = True, **filters) -> list[Hit]:
    """RRF of the keyword ranking and the flat vector ranking (index.keyword.candidates each)."""
    k = k or s.index.search.k
    n = s.index.keyword.candidates
    vec = vector_candidates(conn, s, qv, n, caption_tag=caption_tag, method="flat", **filters)
    kwd = keyword_candidates(conn, s, text, n, caption_tag=caption_tag, model_id=qv.model_id, **filters)
    fused = rrf([vec, kwd], s.index.keyword.rrf_k)
    return collapse_hits(fused, k) if collapse else fused[:k]


def check_plan(plan: str, method: str, model_id: str) -> None:
    """Raise unless the plan does what the method promises: flat touches no ANN index, ivf / hnsw use
    their own model's index (and so never fall back to a full scan of the vectors)."""
    used = {m for m in ("ivf", "hnsw") if f"using {ann_index_name(model_id, m)} " in plan}
    if method == "flat":
        if "using event_emb_" in plan:
            raise AssertionError(f"flat search used an approximate index:\n{plan}")
        if "Seq Scan on event_embeddings" not in plan:
            raise AssertionError(f"flat search did not scan event_embeddings:\n{plan}")
    elif used != {method}:
        raise AssertionError(f"{method} search used {sorted(used) or 'no ANN index'}:\n{plan}")


def explain(conn, s: Settings, qv: QueryVector, *, caption_tag: str, method: str, k: int = 5,
            iterative_scan: str | None = None, **filters) -> str:
    """EXPLAIN (ANALYZE) of the exact SQL `search` runs for this method."""
    where, p = _filters(s, caption_tag, filters.get("video_id"), filters.get("t_range"),
                        filters.get("window_set", "gated"))
    with conn.transaction():
        set_method(conn, s, method, iterative_scan)
        rows = conn.execute("EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF) " + vector_sql(s, qv, where, method),
                            {**p, "q": qv.values, "model": qv.model_id, "n": k}).fetchall()
    import re

    # the 1,024-number query literal makes the plan unreadable
    return "\n".join(re.sub(r"'\[[-0-9.,e]+\]'", "<query>", r[0]) for r in rows)
