# 0011: Event store and vector search: Postgres + pgvector, flat search by default

- **Date:** 2026-12-18
- **Status:** Accepted and applied: `compose.yaml`, `index:` in `configs/default.yaml`, `src/anveshan/index/`.
  Replaces the SQLite + FAISS plan in `docs/design.md`.
- **Spec:** `docs/prompts/stage4-indexing-prompt.md`. Results:
  `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`. Explainers: `docs/concepts/vector-indexes.md`,
  `docs/concepts/keyword-and-hybrid-search.md`.

## Context

Stage 4 turns caption events into an index the agent can search by meaning (vectors) and by facts (video,
time, gate). The earlier plan was SQLite for facts plus a separate FAISS file for vectors. That splits one
query across two stores: "events like X in video V between 60 and 120 s" means asking FAISS for many
neighbours, then filtering them in SQLite and hoping enough survive.

## Decision

- **One store: Postgres 18 + pgvector 1.0.0** in Docker (`compose.yaml`: image pinned by digest, named
  volume, health check, port bound to 127.0.0.1). The password is `POSTGRES_PASSWORD` in `.env`.
- **Tables:** `videos`, `tracks`, `windows` (with `gate_kept`), `events` (raw caption events, window time,
  embedded text, full-text vector), `embedding_models`, `event_embeddings`, `event_groups`, and
  `embedding_cache`. An event's key is `tag|grid|video|window|event`, so it is the same on every rebuild.
- **Build:** `python -m anveshan.index build --tag <tag> --split <split>` replaces one caption set in one
  transaction. Rebuilding gives byte-identical rows; on dev the second build hit the embedding cache for
  all 974 texts.
- **Search method: `flat` (exact) by default.** `ivf` and `hnsw` stay as config options, with settings in
  `index.search`.
- **Vectors of different models are never compared.** Every vector query filters on the query vector's
  own model (`QueryVector` carries it); approximate indexes are *partial*, one per model; a CHECK ties each
  vector's length to its model's size.
- **Each method gets what it promises**, checked with `EXPLAIN` (`search.check_plan`, in the tests and
  the eval):
  - `flat`: index scans off, so Postgres compares the query with every candidate (Seq Scan + Sort).
  - `ivf` / `hnsw`: sequential scans **and sorting** off, so the only way to return rows in distance
    order is that method's own ANN index. HNSW indexes cosine distance (`<=>`), IVF inner product
    (`<#>`): on unit vectors they rank identically, and a query can only reach its own method's index.
  - Filtered ANN queries use pgvector's iterative scan (`relaxed_order`), and results are re-sorted.
- **A reranking stage follows the vector search** (added 2026-12-18, decision 0015): the top 20 raw
  candidates are rescored by a cross-encoder before repeats are collapsed. Search stays one call:
  `search(..., reranker=..., query_text=...)`.

## Results (dev, 2 caption sets, ~1,000 events each)

| | flat | ivf (32 lists, 8 probes) | hnsw (m 16, ef 40) |
|---|---|---|---|
| Share of flat's top 10, all videos | 100% | 91.5–94.3% | 96.6–98.0% |
| Queries short of 10 rows, iterative scan off → on | 0 | 0 → 0 | 5–7 → 0 |
| p50 latency, all videos (search SQL only) | 3.1–3.4 ms | ~0.6 ms | ~0.6 ms |

At this size every method is fast enough; flat is the only one that is exact, so it is the default.

## Alternatives considered

- **SQLite + FAISS (the old plan):** two stores, filters applied after the vector search, and no shared
  transaction for rebuilds.
- **A dedicated vector database (Qdrant, Weaviate):** good filtered search, but a second service next
  to a relational store we need anyway for tracks, windows and timelines.
- **HNSW by default:** it doesn't return exact results, and at about 1,000 vectors per caption set
  exactness costs 3 ms.

## Consequences

- Two planner problems were found only by checking plans; both are now tested:
  - With both ANN indexes on the same operator, an `hnsw` query used the IVF index.
  - With only sequential scans off, a selective filter (one video) made Postgres skip the ANN index and
    sort that video's rows exactly: a silent fallback.
- **Switch to `hnsw` when one caption set passes roughly 100k events**, or when flat's p99 latency
  matters to the agent. Re-check the share of flat's top 10 then, since 96.6–98.0% is measured on ~1,000
  vectors.
- The ANN indexes are rebuilt on every build (IVF's clusters are fitted to the rows present).
- Reranker scores live in a `rerank_cache` table next to the embedding cache, so reruns call no model.
- Production on test: the gate runs before captioning, so every stored window has `gate_kept = true`.
