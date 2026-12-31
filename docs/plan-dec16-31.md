# Anveshan: Dec 16–31 plan (indexing → tools → agent → benchmark → UI → demo)

## Context

The perception and captioning half is done and measured, but only on the **dev split**:
- Detection and tracking: yolo11m/l + ByteTrack (0005). Track-activity gate: `trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1` (0010).
- Captioning on an 8/6 grid (0007) with a judge (0008). Qwen is tuned to 2x upscale + prompt v2, which is provisional (0009). Gemini Flash recall is 0.720; Qwen x2-v2 is 0.536.
- Captions exist for 3 tags × 32 dev videos (1.1 h, 239 UCA sentences).

**Not started:** the 90 test videos (2.8 h, 724 sentences) have no perception or captions, and `data/index/` is empty. `index/`, `tools/`, `agent/`, `mcp_server/` and `api/` are empty packages. There are no questions, harness or frontend yet. The design doc's Dec 25 schedule has slipped. The new deadline is **Dec 31**, including the UI and demo.

Decided in this session:
- **Scope:** full 2×2 grid ({Gemini, Qwen} planner × {Gemini, Qwen-VL} vision) × {RAG, agent}. The Indian labelling is cut; 2–3 Indian clips are kept only as demo showcase.
- **Frontend:** React + Vite, built by Claude, aiming above "plain". You learn nothing here on purpose.
- **Time:** 6–7 h/day. **Away:** Dec 19 *or* 20, and Dec 26. Unattended jobs are placed on those days.
- **13 working days:** Dec 17, 18, 19/20, 21, 22, 23, 24, 25, 27, 28, 29, 30, 31.

## How each stage runs (learning first, same rhythm as Stages 1–3)

Each stage follows the same steps:
1. **Learn (45–90 min):** Claude writes a `docs/concepts/<topic>.md` primer with the formula, a worked example on real dev numbers, the design choices and the weaknesses. You read it, then answer the stage's open design questions yourself.
2. **Decide:** you make the calls. Claude only lays out the trade-offs with numbers.
3. **Prompt doc** in `docs/prompts/stageN-*.md`, then tests, then code, then a dev run.
4. **Close:** a decision record in `docs/decisions/00NN-*.md`, plus 3 interview questions on the stage that you answer in your own words (a self-check, written into the concept doc).

Hard rule for the schedule: if a stage overruns by half a day, cut a stretch item from that stage. Learning blocks stay.

## Day-by-day

### Dec 16 (tonight): overnight job
- Done already: the 0009 edit is committed and `stage3c-qwen-tuning` is merged into `main` (2eabc67).
- Start **perception on the 90 test videos** unattended (the existing `ingest/perceive.py`, both detectors as on dev).

### Dec 17–18: Stage 4, indexing (the core of retrieval)
**Done 2026-12-18** (decisions 0011–0014; summary `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`): Postgres + pgvector replaced SQLite + FAISS; bge-large, flat search, groups for repeats; search recall@5 on described events 70.1% / 42.5% (Gemini, one video / all videos), 62.5% / 32.0% (Qwen x2-v2); the gate costs nothing measurable; keyword and hybrid add nothing. Follow-ups the same day (0015): Qwen3-Embedding and scene text tie with bge-large; Qwen3-Reranker-0.6B on the top 20 is on by default (Gemini 74.9% / 49.1%).
**Learn:** text embeddings and cosine similarity; exact (flat) vs IVF/HNSW in pgvector (at about 1k events per caption set, exact search is the right answer, and why); Postgres full-text search (not BM25); hybrid search with Reciprocal Rank Fusion; recall@k and MRR.
**Decide:**
- What text gets embedded (action only, or who+action+where+scene).
- The embedding runtime. This env cannot use torch serving, so the choice is fastembed (ONNX, CPU) bge-small/bge-base, a Gemini embedding API, or vLLM `--task embed` (which competes for the GPU). Recommendation: fastembed on CPU.
- How to merge near-duplicates across overlapping windows (reuse `is_duplicate` from `caption/consolidate.py`, or merge across windows).
- Whether event times use the phase third or the whole window.
- Whether to build the index from gated windows only, matching production (gate from 0010).
**Build:** `src/anveshan/index/{db.py, schema.sql, embed.py, build.py, grouping.py, search.py, __main__.py}`. It reads `data/captions/<tag>/W8_S6/<split>/events.parquet` (from `caption/consolidate.build_tables`) and writes the `videos`, `tracks`, `windows`, `events`, `event_embeddings` and `event_groups` tables in Postgres + pgvector (`compose.yaml`). Track rows come from the Stage 1 perception tables. The tag comes from config, never hard-coded (0009 is provisional).
**Measure (Dec 18):** a retrieval-only eval on dev. Every UCA sentence is a query; a hit means a retrieved event overlaps the GT span. Report recall@1/5/10 for BM25, dense and hybrid, for each caption tag. This is the first real number on the retrieval side and tells us how much the agent has to make up for.
**Close:** decisions 0011–0014. Concept docs `embeddings-and-similarity`, `vector-indexes`, `keyword-and-hybrid-search`, `overlapping-windows-and-grouping`, `retrieval-metrics`. On the evening of Dec 18, start **test-split captioning**, Qwen (about 25 min GPU) then Gemini (about $6), using the gate config.

### Dec 19: Stage 5a, tools
**Done 2026-12-21** (decision 0016; summary `runs/tools/eval/dev/20261221-165803_bc12d68/summary.md`):
`src/anveshan/tools/` with search_events, get_timeline (coverage gaps), zoom_in (frame budget, regions),
list_tracks (replaces track_person) and cut_clip (MCP/API only); one dispatcher with usage / model-output /
infrastructure errors; descriptions in `docs/prompts/tools_v1.md`. search_events equals Stage 4 search on
478/478 dev queries; planner context ≈ 10.9k tokens. Pending: G2 (needs the reranker server) and G3 zoom
accuracy (Qwen needs vLLM; Gemini ≈ $10, refused above $2 without `--yes`).
**Learn:** tool design for LLMs: typed schemas, short structured results, error messages the model can act on, output caps. Also ffmpeg keyframe-accurate cutting.
**Decide:**
- The `zoom_in` budget: fps and resolution, plus a max of N calls per question.
- Whether `get_timeline` stays separate from `search_events`.
- The **GPU constraint**: the 16 GB card serves one model. A Qwen3-8B planner and a Qwen-VL `zoom_in` can't run together. Recommendation: in the all-open config, serve **Qwen3-VL-8B as both planner and vision model**, since it does tool calling. That also needs `max-model-len` raised from 8192 to about 16k, so check it fits.
**Build:** `src/anveshan/tools/{search.py, timeline.py, zoom.py, track.py, clip.py, schemas.py}` as plain typed functions over the index. `zoom_in` reuses `caption/clips.build_model_clips`/`resize_frames` and `caption/clients.make_client`. `cut_clip` writes under a new `paths.evidence_clips`. One test per tool on 2–3 dev videos.

### Dec 20 (or 19): away, unattended
- Finish test captioning if it's still running, then consolidate and **build the test indexes** for both tags (Stage 4 code). Swap with Dec 19 if you're away on the 19th.

### Dec 21: Stage 5b MCP + Stage 6a question generators
**5b done 2026-12-23** (decision 0018): `src/anveshan/mcp_server/` over the low-level SDK `Server`, stdio and
streamable HTTP, resources + `investigate` prompt (`docs/prompts/mcp_v1.md`). stdio ready in 0.51 s. Claude
Code smoke test on Vandalism036_x264 answered with 4 zoom checks ($0.009) despite the reranker being down.
**Learn:** MCP: tools, resources, the stdio vs streamable-HTTP transports, and how Claude Desktop/Claude Code discover tools.
**Build:** `src/anveshan/mcp_server/server.py` (official Python SDK, both transports) wrapping the Stage 5 functions. Smoke test it from Claude Code/Claude Desktop with one real question. That is the first "it works" moment.
**Afternoon:** start Stage 6. Write generators for Level 1 (a UCA sentence → its window) and Level 3 (sentences from other videos, filtered by an LLM check that they don't happen).

### Dec 22: Stage 6b question set
**Stage 6 done 2026-12-26** (decision 0019): `eval/questions_dev_v6.json` (617 questions) and
`eval/questions_test_v3.json` (1,788). Hand-check of 50 test events: about 20% wrong answers or bad questions,
fixed where found; report that share next to the final scores.
**Learn:** building a synthetic eval set: leakage, negatives with the order swapped, how a rephrase can change the meaning, and how many questions a given CI width needs.
**Build:** Level 2 templates ("right after A?", "does B happen after A?" with swapped negatives). Rephrase with an LLM, keeping the GT fixed (reuse the Anthropic client in `eval/judge.py`). Write `eval/questions_v1.json` with dev and test splits, plus a generator in `src/anveshan/eval/questions.py`.
**Your manual work (about 2 h):** hand-check 50 questions and drop or fix the ambiguous ones. That review creates `questions_v2`; v1 is never edited.
**In parallel (Claude):** scaffold the FastAPI + React frontend against stub endpoints, so the UI isn't squeezed at the end.

### Dec 23: Stage 7a, RAG baseline + scoring
**Learn:** temporal IoU, Recall@1 at IoU 0.5/0.7, the not-found rate vs wrongful refusals, and structured answers.
**Build:** `src/anveshan/agent/rag.py` (embed → top-5 → one structured answer) and `src/anveshan/eval/{metrics.py, harness.py}`. The harness takes questions, writes answers + traces + scores, and records the run with its config and git hash (reuse `ingest/runlog.start_run`). Produce the **first end-to-end numbers on dev** with the Gemini planner and both indexes.

### Dec 24: Stage 7b, agent loop (Gemini planner)
**Agent built and measured 2026-12-29** (decision 0017): `src/anveshan/agent/{loop,middleware}.py`, prompt `agent_v2`. On 357
dev questions from unused videos: agent with `zoom_in` 147 right, agent on captions only 140, all captions in one call
128, RAG 126. $0.022 a question; Stage 7b cost about $20. `find_boundaries` was built and not adopted (16 fixed, 13
broken). Sonnet as the agent's planner: 143 of 357
right against Gemini's 147, with more events found and more invented.
**Learn:** function calling on the wire (OpenAI-style `tools`/`tool_calls` messages), loop structure, stop conditions, the step and token budget, context growth, and forced final answers.
**Build:** `src/anveshan/agent/{loop.py, prompts, trace.py}`: built with LangChain's agent API on LangGraph (changed 2026-12-26; it was to be written by hand). Every step goes to JSONL (tool, args, result, tokens, latency). The system prompt lives in `docs/prompts/agent_v1.md`. Run on dev and compare with RAG per level.

### Dec 25: Stage 7c, open planner + fairness
**Learn:** how vLLM's tool-call parsers (hermes) turn text into calls, why small models loop, and how to keep prompts identical across planners.
**Build:** the Qwen planner via `serving/serve.sh` (as decided Dec 19). Run the full dev grid of 8 configs once, briefly, to make sure nothing crashes.

### Dec 26: away, unattended
- The **full dev grid** runs (8 configs), tracing to LangSmith (changed 2026-12-26; 8 × 617 questions ≈ the free plan's 5,000 traces a month). Optionally, an unattended Claude session polishes the frontend against the real API.

### Dec 27: Stage 8a, error analysis
**Learn:** failure taxonomies, and where fixing on dev turns into overfitting.
**Do:** read 50 failures and sort each into retrieval miss, wrong caption, window off, planner loop or invented answer. Fix the **two biggest** causes on dev only, then rerun dev.

### Dec 28: Stage 8b, test run + statistics
**Test run done 2026-12-31** (RAG and the main system on 1,000 questions, budget): decision 0021.

**Learn:** bootstrap CIs and the *paired* bootstrap for agent vs RAG on the same questions; the cost model (API $ vs GPU-hour pricing); p50/p99 latency.
**Do:** **run the test split once**. Build the results tables with CIs, cost per question, latency and tool calls. Decision 0012 (agent design) and a concept doc `agent-eval-statistics.md`. Make the final Qwen-variant call for 0009 from the end-to-end numbers.

### Dec 29–30: Stage 9, UI + demo
- **Claude builds:** FastAPI (`src/anveshan/api/app.py`) with endpoints to index a folder (with progress), ask (SSE stream of agent steps), and serve clips and the event timeline. React + Vite in a new top-level `web/`: an investigation view with a question box, a live step trace, the answer with cited timestamps, an inline evidence clip player and a video timeline strip marking the events, plus a results page with the benchmark tables. You review and test it.
- **Dec 30:** pick the one demo question where the agent clearly beats RAG. Record the MCP demo in Claude Desktop and the 2-minute demo video. Run 2–3 Indian showcase clips through it.

### Dec 31: write-up + buffer
- README (what it is, architecture, how to run, results, failure analysis, cost per footage-hour, limitations), the blog post draft, and the resume line with real numbers. Anything that slipped goes here.

## Risks (and what gets cut first)
1. **Qwen planner tool calling is unreliable:** report it as a finding and cap its steps. Don't burn more than half a day.
2. **GPU contention** (one model at a time): handled by the single-model Qwen3-VL decision on Dec 19. If 16k context doesn't fit, use Gemini for `zoom_in` in that config and label it clearly.
3. **Schedule slip:** cut in this order: Level 2 LLM rephrasing → `track_person` → the Indian demo clips → the blog post. Learning blocks, the test run and the demo are never cut.

## Critical files
- New: `src/anveshan/index/*`, `src/anveshan/tools/*`, `src/anveshan/mcp_server/server.py`, `src/anveshan/agent/{rag,loop,trace}.py`, `src/anveshan/eval/{questions,metrics,harness}.py`, `src/anveshan/api/app.py`, `web/`, `eval/questions_v1.json`, decisions 0011–0012, `docs/concepts/*` for each stage.
- Config: new `index:`, `tools:`, `api:` and `eval.questions:` blocks in `configs/default.yaml`; extend `agent:` and `models:` (`models.vision/planner` still name Qwen2.5 and need updating). Every value lives in config.
- Reuse: `caption/consolidate.py`, `caption/schema.phase_interval`, `caption/clips.py`, `caption/clients.py`, `eval/uca.py`, `eval/judge.py`, `ingest/runlog.py`, `config.py`.

## Verification (per stage, and at the end)
- `uv run pytest` and `uv run ruff check` pass at the end of every stage.
- Stage 4: retrieval recall@k table on dev. Stage 5: tool tests plus one MCP call from Claude Code. Stage 7: dev numbers for RAG and the agent. Stage 8: test-split tables with CIs.
- Final: `uv run anveshan-api` + `web` dev server. Ask the demo question in the browser and see the live steps, the cited timestamps and a playing clip. Run the same question from Claude Desktop over MCP.
