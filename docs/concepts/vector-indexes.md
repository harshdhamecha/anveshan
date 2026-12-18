# Vector indexes: flat, IVF and HNSW (and how Postgres chooses)

Finding the nearest vectors means comparing the query with stored vectors. A **vector index** is a way to
avoid comparing with all of them.

- Code: `src/anveshan/index/db.py` (indexes), `src/anveshan/index/search.py` (`set_method`, `check_plan`)
- Decision: `docs/decisions/0011-event-store-and-vector-search.md`

## The three methods

| Method | How it works | Exact? | Settings (`index.search`) |
|---|---|---|---|
| **flat** | compare the query with every candidate, sort | yes | — |
| **IVF** (ivfflat) | cluster vectors into `lists` groups at build time; search only the `probes` clusters nearest the query | no | lists 32, probes 8 |
| **HNSW** | a layered graph of neighbours; walk from an entry point towards the query, keeping `ef_search` candidates | no | m 16, ef_construction 64, ef_search 40 |

**IVF in one picture:** 1,000 vectors in 32 clusters is ~30 per cluster. With 8 probes you compare with
~250 vectors instead of 1,000. If the true nearest neighbour sits just across a cluster boundary, you miss
it. IVF's clusters are fitted to the rows present when the index is built, so it is rebuilt on every build.

**HNSW in one picture:** each vector links to ~16 neighbours. Search hops along links, always towards
vectors closer to the query, like asking for directions. It's usually more accurate than IVF at the same
speed, and needs no rebuild as rows are added.

## Dev numbers (gated, raw top 10 vs flat)

| Captions | Scope | ivf: share of flat's top 10 | hnsw | p50 ms flat / ivf / hnsw |
|---|---|---|---|---|
| Gemini | all videos | 94.3% | 98.0% | 3.12 / 0.57 / 0.55 |
| Qwen x2-v2 | all videos | 91.5% | 96.6% | 3.44 / 0.55 / 0.56 |

At ~1,000 vectors, flat costs 3 ms and is exact, so **flat is the default**. These numbers show IVF and
HNSW work; they don't rank them at this size.

## Postgres chooses the plan, not you

You write SQL; the **planner** picks how to run it from its cost estimates. Two problems appeared on dev,
and only `EXPLAIN` showed them:

1. **An `hnsw` query used the IVF index.** Both indexes were on the same expression with the same
   distance operator, so the planner took whichever it estimated as cheaper. There is no setting to turn
   off one index type. Fix: HNSW indexes cosine distance (`<=>`) and IVF inner product (`<#>`). On
   length-1 vectors they rank identically, and each query can only use its own method's index.
2. **With a video filter, the "approximate" methods became exact.** Searching one video (46 events), the
   planner found that video's rows through an ordinary B-tree index and sorted them by exact distance,
   skipping the ANN index. Fix: for `ivf`/`hnsw`, switch off sequential scans **and sorting**, so the only
   way left to return rows in distance order is the ANN index.

`flat` switches index scans off, so it can never silently use an approximate index. `check_plan` asserts
each method's promise on its plan; the tests and the eval run it.

## Filters and too few rows

An ANN index returns its nearest candidates first, and the `WHERE` filters (video, time range,
`gate_kept`) are applied afterwards. If most of those candidates are from other videos, fewer than `k`
rows survive.

| Asking for 20 rows, Shooting046 only (Gemini) | iterative scan off | on (`relaxed_order`) |
|---|---|---|
| HNSW | **1 row** | 20 |
| IVF | **5 rows** | 20 |

**Iterative scan** (pgvector ≥ 0.8) keeps reading the index until enough rows pass the filters.
`relaxed_order` may return rows slightly out of order, so search re-sorts them.

## Interview questions

1. **When would you pick HNSW over exact search, and what would you measure first?**
   When exact search is too slow for the latency budget (here, roughly 100k+ vectors per collection).
   Measure recall against exact (share of the exact top-k returned) and p99 latency, with the filters
   you actually use.
2. **Why can a filtered ANN query return fewer than k results, and how do you fix it?**
   The index returns its nearest candidates and the filter then drops most of them. Fixes: iterative
   scan, a larger candidate pool (`ef_search`), or partitioning by the filter column.
3. **How do you know a database query really used the index you think it did?**
   Read the plan (`EXPLAIN ANALYZE`) and assert on it in tests. Here it caught an HNSW query using the
   IVF index, and approximate queries silently running exact.
