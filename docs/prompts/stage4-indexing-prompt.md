# Stage 4 — Event index and retrieval (Postgres + pgvector)

## 0. How to work (read first)

- **Start in plan mode.** Read the repo (especially `caption/consolidate.py`, `ingest/gate.py`,
  `ingest/runlog.py`, `eval/caption_metrics.py`, `eval/gate_impact.py`, `eval/judge.py`, `eval/uca.py`,
  `config.py`), then present a plan and **wait for my approval** before writing code.
- **Precondition:** the `runs/` and `data/perception/` layout migration is committed. If `git status`
  still shows it as uncommitted, stop and ask.
- **Don't assume. Ask.** If a file, column, setting or number isn't where this prompt says, stop and ask.
- **Explain as you go.** I'm learning while building. For each design choice, say in 2–3 sentences what it
  is and why, with a concrete example from our data.
- **Strict scope.** No agent tools, MCP, RAG baseline, question set, new captioning or test-split data.
- **Downloads and paid calls need my go-ahead:** the Postgres image, embedding weights, judge calls.
- **Environment.** Use the app uv env. No vllm or torch-based serving code here. Never touch `serving/`
  or `~/serving/.venv`.
- **Secrets** (Anthropic key, database password) come from `.env`. Never print or log them.
- **Never commit without asking me.**
- **Don't over-engineer.** Plain SQL and small functions. No ORM, no LangChain.

## 1. Goal

Turn the caption events into an index that can be searched by meaning and by facts, and measure it.

> 1. If an event was described, how often is its caption in the top 5?
> 2. How much search quality does the gate cost?
> 3. Do keyword or hybrid search add anything over embeddings?

## 2. Already decided (don't reopen)

| Topic | Decision |
|---|---|
| Store | Postgres + pgvector, in Docker. Replaces SQLite + FAISS |
| Embedding model | `BAAI/bge-large-en-v1.5` default; `Qwen/Qwen3-Embedding-0.6B` as a config option |
| Embedded text | `{who} {action}, {where}`. Objects, scene, phase and anomaly are columns only |
| Search method | `flat` default; `ivf` and `hnsw` as config options |
| Event time | The whole window. `phase` is only for ordering inside a window |
| Overlapping windows | Keep every raw event; link repeats with a `group_id`; collapse when returning results |
| `is_duplicate` | Stored, never used to drop rows: it ignores `who`, so it marks different people as duplicates |
| Gate on dev | Index all 675 windows with `gate_kept`. Gated is the main result, ungated the reference |
| Gate on test / production | Applied before captioning, so only kept windows are stored |
| Video scope | Search within one video or across all; the video is an optional filter |
| Headline metric | Recall@5 on described events, with end-to-end recall@5 beside it |

## 3. Inputs (confirm each exists before planning)

- Captions: `data/captions/<tag>/W8_S6/dev/{events,windows}.parquet` for `gemini-3.8-flash` (975 events)
  and `qwen3vl8b-fp8-x2-v2` (1,075 events). Tags come from config; decision 0009 is provisional.
- Tracks: `data/perception/yolo11m/dev/<video_id>/tracks.parquet`.
- Gate: the `gate:` block (decision 0010), applied with the existing `gate_input` and `select_windows`.
  Expect 504 of 675 windows kept.
- Queries: the 239 dev UCA sentences, loaded with the existing Stage 3b loader.
- Ungated judge results: `runs/captions/metrics/judge/20261215-221502_2292bf6/judge_results.parquet`.
- Gated judge results: `runs/gate/impact/track/judge/20261215-125952_55d751a/judge_results.parquet`, rows
  where `gate` is the chosen gate. The Gemini rows are usable (167 of 239 described). The `qwen` rows are
  for Qwen's **v1** captions, so don't use them for `x2-v2`.
- Gated labels for `x2-v2`: build the gated items with `gate_impact.build_gated_items` and the judge cache.
  Of 239 events, 227 need a judgement: 188 are unchanged by the gate and already cached, and 39 need new
  calls (Part E, step 2). Of the other 12, 8 have no captions and 4 lose all their windows. Both count as
  not described. Recount before asking for my go-ahead.

## 4. Work

### Part A — Database

1. A `docker compose` file with a pinned Postgres + pgvector image, a named volume, a health check, and a
   port bound to localhost only. Connection settings in config, password in `.env`.
2. Propose a schema in the plan, with one example row per table. Starting point:
   - `videos`: id, split, category, duration
   - `windows`: video, index, start, end, caption tag, status, scene, `gate_kept`, gate name
   - `tracks`: video, track id, class, start, end
   - `events`: caption tag, video, window, event index, start, end, phase, who, action, objects, where,
     anomaly, `is_duplicate`, embedded text
   - `event_embeddings`: event, embedding model, vector
   - `event_groups`: event, embedding model, window set (`gated` or `all`), `group_id`
3. Events need a stable unique key, e.g. (caption tag, grid, video, window, event index).
4. Vectors from different models must never be compared, even though both have 1,024 numbers. Every vector
   query filters on one model; make it impossible to forget.

### Part B — Embeddings

1. One small interface (`embed_documents`, `embed_queries`) with two providers chosen in config:
   - `fastembed` (CPU) for `bge-large`
   - an OpenAI-compatible HTTP endpoint for Qwen, which I start myself. If it isn't running, fail with a
     clear message.
2. Each model has its own query instruction in config. Check whether the library already adds it, so it is
   applied exactly once. Documents get no instruction.
3. Normalise vectors to length 1. Check the stored dimension against the model's.
4. Cache by (model, text hash), so rebuilding doesn't re-embed unchanged text.

### Part C — Build and group

1. `python -m anveshan.index build --tag <tag> --split dev` loads a whole caption set in one transaction.
   Rebuilding replaces that tag and split only, and gives the same result every time.
2. **Grouping rule:** link two events when they are from the same video and caption tag, in windows whose
   indices differ by exactly 1, with cosine similarity ≥ `group_min_similarity`. Link the most similar
   pairs first; an event links to at most one event in the previous window and one in the next. Linked
   chains share a `group_id`.
3. Compute groups **separately** for the gated and full window sets. Otherwise a skipped window could link
   two events that production would never link.
4. The threshold is 0.9 for `bge-large`. It is untested for Qwen: leave it unset and refuse to group until
   it is set.
5. Show me 10 random links and the 5 longest groups.

### Part D — Search

1. One typed function: query text, plus optional video, time range, window set, `k` and collapse on/off.
   It returns event id, video, start, end, text, similarity, `group_id` and how many repeats were collapsed.
   The Stage 5 tool will wrap it.
2. **Collapse:** show each group once, as its best-scoring event with that event's own 8 s window. Collapse
   before cutting to `k`, so the caller still gets `k` different results.
3. **Methods:** `flat`, `ivf` and `hnsw`, with their settings in config.
   - Postgres chooses its own query plan. `flat` must not silently use an approximate index, and
     `ivf`/`hnsw` must not silently fall back to a full scan. Verify each with `EXPLAIN`.
   - Filters combined with `ivf`/`hnsw` can return fewer than `k` rows. Show whether this happens and how
     you handle it.
4. **Keyword and hybrid, for comparison only:** Postgres built-in full-text search, matching **any** query
   word (requiring all words would return almost nothing for full sentences), and RRF with k = 60. State
   that this ranking is not BM25. No BM25 extension.
5. `python -m anveshan.index search "..."` for trying queries by hand.

### Part E — Evaluation

**Correct result.** For each sentence the judge marked as described, `matched_event` names one caption.
Captions are numbered as in `format_captions`, over windows overlapping the event by ≥ min(1 s, event
duration). Verify the numbering against `n_caption_events` for all 239 events before using it.

- **Strict:** the returned event is the matched caption.
- **Group (headline):** the returned event is in the matched caption's group **and** its window overlaps
  the true event by the rule above. Always report strict beside it.

**Scores**

| Score | Events counted |
|---|---|
| Caption recall | all 239 |
| **Search recall@5 (headline)** | described events only |
| End-to-end recall@5 | all 239 (undescribed = miss) |
| Time-only recall@5 | all 239 |

Also recall@1, recall@10 and MRR@10, and a random-ranking baseline beside every recall.

**Steps**

1. **Reproduce first.** Ungated, strict, no collapse, `bge-large`, flat, one video: search recall@5 should
   be close to 0.686 (Gemini) and 0.586 (Qwen); across all videos 0.424 and 0.312. Explain any difference
   above 0.02 before going on.
2. **Main table:** both caption tags × {one video, all videos} × {gated, ungated}, with collapse on.
   For gated runs, "described" must come from judging only the kept windows' captions. If labels are
   missing, show the number of calls and estimated cost, then **wait for my go-ahead**.
3. **Comparisons against the default:** keyword, hybrid, collapse off, and the joined text of all events in
   a window (a hit if the window contains the correct caption). Run the joined-text test in memory, with no
   schema change. Include Qwen embeddings only if I start the server.
4. **Uncertainty:** paired bootstrap by video, 95% intervals. Call it a tie if the interval includes 0.
5. **IVF and HNSW:** share of flat's top 10 returned, rows returned under filters, and p50/p99 latency.
   Measure latency alone, after warm-up. This proves they work; it doesn't rank them at this size.
6. **Repeats:** share of top-5 slots overlapping an earlier result with similarity ≥ 0.85, before and after
   collapsing.
7. **Failures:** 10 described events missed in the top 5, each with the query, the correct caption, the
   top 3 results and a one-line reason.

## 5. Don't compute

IoU-based scores (agent stage), "not found" scores, test-split numbers, or new threshold sweeps.

## 6. Outputs

- **Code:** `src/anveshan/index/` (database, embeddings, build, grouping, search, CLI) and
  `src/anveshan/eval/retrieval.py`. Confirm the names in the plan.
- **Config:** typed `index:` section with connection, embedding providers, grouping, search and evaluation
  settings. Replace the stale `models.embedding` and `paths.index` entries.
- **Dependencies:** list what you want to add, and whether `faiss-cpu` can go. Ask first.
- **Runs:** `runs/index/build/<tag>/<grid>/<split>/<ts_git>/` and `runs/index/eval/<split>/<ts_git>/`, with
  a manifest (git commit, config hash, input hashes, image and extension versions, embedding model) and a
  `summary.md` that opens with one headline sentence per caption tag.
- **Tests:** small and synthetic:
  - building twice gives identical rows, and every event has exactly one vector per built model
  - filters never return another video, time range or `gate_kept = false` event
  - two people doing the same action both stay in the index
  - grouping links neighbouring windows only, and a gated-out window breaks the chain
  - collapse returns `k` different groups when enough exist
  - search never mixes embedding models, and the query instruction is applied once
  - metric functions match a hand-worked example

  Database tests use a separate test database and skip with a clear message when Postgres isn't running.
- **Docs, after I've seen the results:**
  - Decisions: `0011-event-store-and-vector-search`, `0012-embedding-model-and-text`,
    `0013-overlapping-windows`, `0014-retrieval-evaluation`
  - Concepts: `embeddings-and-similarity`, `vector-indexes`, `keyword-and-hybrid-search`,
    `overlapping-windows-and-grouping`, `retrieval-metrics`, each with real dev numbers and 3 interview
    questions
  - Update the SQLite + FAISS lines in `CLAUDE.md`, `README.md`, `docs/design.md` and the Dec 16–31 plan

## 7. Order of work and stop points

1. Plan, schema, dependencies and downloads → **wait for approval.**
2. Parts A–C on both dev caption sets; row counts, 10 links, 5 longest groups → **show me.**
3. Part D; one example query per method with its query plan → **show me.**
4. Part E step 1 (reproduction) and the judge-label check → **wait for go-ahead.**
5. The rest of Part E → **show me `summary.md`.**
6. Docs, then `uv run pytest` and `uv run ruff check`. **Don't commit; ask.**

If this runs half a day over, cut in this order: joined-text comparison, Qwen embedding run, hybrid search.
