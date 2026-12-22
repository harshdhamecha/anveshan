# Stage 5a — Agent tools

## 0. How to work (read first)

- **No stop points.** Read the repo, then work straight through to the end of §7. Don't pause for approval
  between parts. Decide small open details yourself, following the rules in this prompt, and list each one
  in the final report (§7, last step).
- **Read before writing:** `index/search.py`, `index/rerank.py`, `index/embed.py`, `index/build.py`,
  `index/schema.sql`, `caption/clips.py`, `caption/clients.py`, `caption/cache.py`, `caption/prompt.py`,
  `caption/schema.py`, `ingest/runlog.py`, `eval/retrieval.py`, `eval/uca.py`, `config.py`.
- **Don't assume.** If a file, column, setting or number isn't where this prompt says, check the repo and
  adapt. Record the difference in the final report; don't stop.
- **Explain as you go.** I'm learning while building. For each design choice, say in 2–3 sentences what it
  is and why, with a concrete example from our data.
- **Strict scope.** No agent loop, no `submit_answer`, no MCP server, no RAG baseline, no question set, no
  API, no frontend. The tools are plain async functions that Stage 5b (MCP) and Stage 7 (agent) wrap.
- **Environment.** The app uv env only. No vllm or torch serving code. **Don't touch `serving/` or
  `~/serving/.venv`.** Fixing the serving scripts (the reranker memory error, a `vl8b-agent` mode) is a
  separate task.
- **Model servers you don't start.** If vLLM (Qwen3-VL on :8000) or the reranker (:8002) isn't reachable
  when a step needs it, skip only that step, write `skipped: <server> unreachable` in the run's
  `summary.md`, and carry on. Tests never need a live server.
- **Paid calls:** Gemini only, in the zoom evaluation (Part G3). The command estimates its cost first, and
  **if the estimate is above $2 it refuses to run** and prints the exact command to rerun with `--yes`.
  This is a CLI guard, not a stop point: run every other part, and list the refused command in the final
  report. No Anthropic calls in this stage.
- **No downloads, no new dependencies.** `ffmpeg` is at `/usr/bin/ffmpeg`, `av` and `opencv-python` are
  installed. If you think a dependency is needed, do without it and say why in the report.
- **Secrets** come from `.env`. Never print or log them. **Never commit**; ask at the end.
- **Don't over-engineer.** Small functions, plain SQL, Pydantic models. No framework.

## 1. Goal

Turn the Stage 4 index and the raw footage into a small set of tools an LLM can call reliably, and measure
each tool on dev before any agent uses it:

> 1. Does every tool return exactly what the layer below it returns, in a form a planner can act on?
> 2. Does the reranker score tell "the event is there" apart from "it isn't"?
> 3. Is `zoom_in` accurate, and does it add anything over the captions?
> 4. How much finer are track boundaries than 8 s windows?

## 2. Already decided (don't reopen)

| Topic | Decision |
|---|---|
| Agent tools (eval) | `search_events`, `get_timeline`, `zoom_in`, `list_tracks` |
| MCP / API only | `cut_clip` (built here, not in the agent's eval tool set) |
| Final answer | Not a tool in this stage. Stage 7 decides (forced `submit_answer` call is the front-runner) |
| Question scope | Single video. The `ToolContext` fixes the video; cross-video search only in MCP/API mode |
| Planners | Gemini **and** Qwen. Every schema must work for Gemini function calling and vLLM's `hermes` parser |
| `search_events` filters | `after=t` keeps events whose window **ends** after t; `before=t` keeps events whose window **starts** before t. Stated in the description, with the 2 s window overlap |
| `get_timeline` | Separate from search. Shows coverage gaps |
| `track_person` | Replaced by `list_tracks`: time boundaries, not identity. No Re-ID |
| Zoom budget | In **frames** (model-neutral), not tokens. Per call `max_frames`; per question `frame_budget`; `max_calls` as a safety cap |
| Spatial zoom | Yes: optional `region` (a frame third, or a track handle) |
| Reranker | On by default (decision 0015), same as Stage 4 |
| Decision numbers | 0016 = tools (this stage), 0017 = agent |

## 3. Inputs (confirm each exists)

- Postgres index (`docker compose up -d`): dev and test, both caption tags.
  - dev: Gemini 975 events, Qwen `x2-v2` 1,075. Dev windows are stored with `gate_kept` (Gemini: 504 kept,
    171 not; Qwen: 487 ok + 17 failed kept, 171 not).
  - test: Gemini 2,876 events, Qwen 3,283. **Test stores kept windows only** (1,398 Gemini; 1,331 ok + 67
    failed Qwen), so a gated-out window on test is a window that is *missing*, not a row.
  - 525 stored `ok` windows have zero events ("looked, nothing notable").
- Perception: `data/perception/yolo11m/<split>/<video_id>/{tracks,detections,windows_W8_S6}.parquet`.
  Sample rate 5 fps (`perception.sample_fps`). Use the detector named in config, not a literal.
- Raw videos: `<paths.eval_videos>/<split>/<category>/<video>.mp4`.
- UCA dev sentences: `data/annotations/uca/dev_v1.json` (239 sentences, 32 videos), via `eval/uca.py`.
- Stage 4 dev retrieval labels and outcomes: through `eval/retrieval.py` (labels, `run_setting`,
  `outcome`). Reranker scores for all Stage 4 dev queries are in `rerank_cache`.
- Measured facts this prompt relies on (recompute and report if they differ): dev person tracks: 934,
  median length 2.0 s, 64% shorter than 4 s, p90 19.8 s.

## 4. Work

### Part A — Foundations (`src/anveshan/tools/`)

1. **`ToolContext`** (one per question), holding: `conn`, `settings`, `embedder`, `reranker`, the split,
   the **vision role** (`gemini` or `qwen`), which fixes **both** the caption tag searched and the zoom
   client, so they can't be mixed. Also: scope (one video, or `None` = all videos for MCP/API), the
   window set (`gated`), budgets and counters, the handle tables and the trace list.
2. **Handles.** The LLM never sees event keys or track ids. Events get `E1, E2, …` and tracks `T1, T2, …`,
   assigned per context in order of first appearance; the same event always gets the same handle within a
   question. The trace records handle and real key.
3. **Errors, three kinds:**
   - `ToolUsageError(message)`: the planner's fault (bad argument, span outside the video, budget spent).
     Rendered to the LLM as `error: <message>`, always with what to do instead
     (`from=200 is past the end; the video is 134.2 s long`).
   - Empty results are normal results with a message saying what was searched and what to try.
   - `InfraError`: model or database unreachable, ffmpeg missing. **Never rendered to the LLM**; it is
     raised to the caller so the harness can mark the question as an infrastructure failure. Wrap
     `ModelUnavailable`, `RerankerUnavailable` and psycopg connection errors.
4. **Dispatcher** `async def call_tool(ctx, name, args) -> ToolOutput`: validate args with the tool's
   Pydantic model (validation errors become usage errors, with the field named), check budgets, run, time
   it, and append one trace record: `{step, tool, args, handles, rendered, result (structured), latency_s,
   tokens_in, tokens_out, cost_usd, error_kind}`. MCP, the agent and the API will all go through this.
5. **Async.** Every tool is `async def`. Sync database work runs through `asyncio.to_thread` with the
   context's own connection; never call `asyncio.run` inside a tool (it breaks under MCP and FastAPI).
6. **Results.** Each tool returns a Pydantic result plus `render() -> str`: short lines, not JSON. Times in
   seconds with one decimal (`134.0–142.0 s`), never `mm:ss`. Every truncation says so
   (`showing 20 of 57; narrow the range`).
7. **Registry and schemas.** One registry: name, args model, description, function, surfaces
   (`agent`, `mcp`, `api`). It generates:
   - OpenAI-style `tools` (vLLM and Gemini's OpenAI-compatible endpoint)
   - Gemini function declarations (google-genai): `$ref`/`$defs` inlined and `title`s dropped, as
     `caption/schema.json_schema` does
   - schemas per scope: with a fixed video, the `video` argument is **removed** from the schema
   Keep arguments flat: basic types, at most two optional arguments per tool, no nested objects, small
   enums.
8. **Descriptions are a prompt.** All tool descriptions live in `docs/prompts/tools_v1.md` (one section per
   tool), loaded the way `caption/prompt.py` loads caption prompts. `tools.prompt_version` goes into every
   trace. They must be identical for both planners and must say:
   - captions are automatic, one set per 8 s window (6 s stride, so neighbouring windows overlap by 2 s),
     and can be vague or wrong; an event's time is its whole window, and `phase` (early/middle/late) only
     orders events inside a window
   - some time ranges were **never captioned** (no activity detected, or captioning failed); no caption
     there doesn't mean nothing happened
   - `zoom_in` looks at the real footage and spends a limited frame budget: use it to check a specific
     thing, not to browse
   - track boundaries are precise to 0.2 s, but one person often appears as several short tracks

### Part B — `search_events(query, after?, before?, k?)` (+ `video?` when unscoped)

1. Wraps `index.search.search` with the context's caption tag, window set `gated`, collapse on, the
   default embedding model and the reranker. **No other code path.** The Stage 7 RAG baseline will call the
   same function.
2. `k`: default `tools.search.k` (5, as in Stage 4), capped at `tools.search.max_k` (10) with a note.
3. A video outside the context's scope is a usage error.
4. One line per hit: handle, window time, phase, `who action, where`, objects and an `[anomaly]` tag when
   set, and `(+n repeats)` from `n_collapsed`. The relevance score is shown only if
   `tools.search.show_score` is true, which Part G2 decides (default `false` until measured).

### Part C — `get_timeline(from_s, to_s)` (+ `video?` when unscoped)

1. Events overlapping the range, ordered by `(start_s, phase rank, event_idx)`, groups collapsed (keep the
   earliest window's copy, show `(+n repeats)`).
2. **Coverage.** Enumerate the video's grid windows from the perception `windows_W8_S6` table, then classify
   each: captioned with events, captioned with zero events, failed, or **not captioned** (dev:
   `gate_kept = false`; test: no stored row). A time point is covered if any captioned window covers it.
   Render uncovered stretches as merged intervals, e.g. `66.0–90.0 s  [not captioned: no activity
   detected]` and `[not captioned: captioning failed]`, in time order between the events. Render covered
   stretches with no events as `[captioned, nothing notable]`.
3. Cap at `tools.timeline.max_events` (20); say how many were left out and suggest a narrower range.
4. Clamp `to_s` to the video duration and say so; an empty or inverted range is a usage error.

### Part D — `zoom_in(from_s, to_s, question, region?)` (+ `video?` when unscoped)

1. **Clients.** Add `ask_video(clip, system, user, schema, fps)` to both clients in `caption/clients.py`,
   and a small text-only `ask_text(system, user, schema)` (needed by Part G3). `caption()` becomes a thin
   wrapper. **Stage 2 must not change:** existing `request_settings()` output and caption cache keys stay
   byte-identical (test it).
2. **Frames.** `frames(span) = min(max_frames, round(span × max_fps))`, `fps = frames / span`. One function,
   used for sampling, charging and the budget message. Spans shorter than `min_span_s` are widened evenly
   around their centre (inside the video); longer than `max_span_s` is a usage error suggesting a split.
3. **Sending frames.**
   - Gemini: clip encoded at the sampling fps, sent with `VideoMetadata(fps=fps)`.
   - Qwen: vLLM resamples every video to `captioning.qwen.server_video_fps` (2 fps). Encode the sampled
     frames at **that** playback rate so every frame is used (the Stage 2 approach). The model then sees
     time stretched; record the stretch factor, and never ask the model for timestamps.
4. **Region.** Optional: `left | centre | right | top | bottom` (a third of the frame), or a track handle
   (`T3`): the union of that track's boxes over the span plus `tools.zoom.crop_pad_frac`. Crop, then resize
   so the longer side is `tools.zoom.crop_long_side` px. Without a region, the whole frame is resized by the
   model's upscale (`tools.zoom.upscale.<model>`; Qwen 2 as in decision 0009). Build clips with the existing
   `sample_frames`, `resize_frames` and `encode_frames`; don't reuse grid-window cache paths.
5. **Answer schema:** `{answer: yes|no|unclear, evidence: str, phase: early|middle|late|throughout}`. Prompt
   in `docs/prompts/zoom_v1.md`: answer only from what is visible; say `unclear` when the view is blocked,
   too small or too dark; describe what is seen before concluding.
6. **Cache** answers and clips under `paths.zoom_cache`, keyed by video sha, span, frames, fps, region box,
   size, question, model, prompt version and sha, and the client's `request_settings()`. A cache hit
   charges the frame budget the same (the agent's behaviour mustn't depend on the cache) but costs $0 and
   is marked `cached` in the trace.
7. **Budget.** Each call charges its frames to `tools.zoom.frame_budget`; `tools.zoom.max_calls` caps the
   number of calls. When a call would go over, it's a usage error. Every result ends with a line computed
   by the same frames function, e.g. `frames left: 64 → fits 2 zooms of 16 s, 2 of 8 s, or 3 of 4 s`.
8. Record prompt tokens, output tokens, latency and cost (Gemini prices from config) per call.

### Part E — `list_tracks(from_s, to_s, kind?)` (+ `video?` when unscoped)

1. `kind`: `person | vehicle | all` (vehicle = the vehicle classes listed in config). Reads the Postgres
   `tracks` table for lifespans and `detections.parquet` for boxes.
2. Per track: handle, class, first and last seen (0.1 s), position at start and at end (frame thirds), and
   **how it ended**: `exited (left edge)` etc. when the last box is within `tools.tracks.edge_frac` of a
   frame edge, else `lost mid-frame (occlusion or missed detection)`; the same for how it started.
3. **Fragment joining** (no model): a track and a later track of the same class are joined as
   `possibly the same` when the gap is ≤ `tools.tracks.join_gap_s` and the first one's last box centre is
   within `tools.tracks.join_dist_frac` of the frame diagonal from the second one's first box centre. Render
   joined chains as one line with the combined span and its parts' handles.
4. Drop tracks shorter than `tools.tracks.min_len_s` unless they are part of a chain. Cap at
   `tools.tracks.max_tracks`, longest first, with a truncation note.

### Part F — `cut_clip(from_s, to_s)` (+ `video?`), MCP/API only

1. ffmpeg (`tools.clip.ffmpeg`, default `ffmpeg`): `-ss` **before** `-i`, re-encoded
   (`libx264 -pix_fmt yuv420p -crf <tools.clip.crf> -movflags +faststart`, no audio), so the cut is
   frame-accurate and plays in a browser. Explain in the concept doc why `-c copy` can't do this.
2. Pad by `tools.clip.pad_s` on each side, clamp to the video, cap at `tools.clip.max_len_s`.
3. Output `paths.evidence_clips/<video>/<start>_<end>.mp4` (ms precision), written to a temp name then
   renamed. An existing file is returned as is.
4. Returns path, start, end and the probed duration.

### Part G — Evaluation on dev (`src/anveshan/eval/tool_eval.py`, one subcommand per step)

Run outputs go to `runs/tools/eval/dev/<ts_git>/` with a manifest (git, config hash, versions, servers
seen) and one `summary.md` covering all steps that ran.

**G1. Regression.** For every dev UCA sentence and both caption tags (one-video scope, gated), the event
keys and order returned by `search_events` must equal `index.search.search` with the Stage 4 settings.
Report the match count; any mismatch is a bug to fix. Stage 4 reranker scores are cached, so this needs no
server.

**G2. Does the reranker score mean anything?**
- Positives: dev sentences whose Stage 4 top-1 hit is correct (group criterion), searched in their own
  video. Scores come from the cache.
- Negatives: each dev sentence searched in one other dev video of a **different** category (seeded
  choice). New pairs need the reranker server; if it's down, write `skipped` and leave `show_score` false.
- Report per tag: AUROC of the top-1 rerank score (and of top-1 cosine, for reference), the score
  distributions, and the threshold at 90% precision. Note that a few negatives may truly happen.
- **Rule, applied without asking:** AUROC ≥ 0.8 for both tags → set `tools.search.show_score: true` and put
  the threshold sentence into `tools_v1.md`. Otherwise keep it false. Report which applied.

**G3. Zoom: is it accurate, and does it add anything over the captions?**

Questions are yes/no forms of dev UCA sentences (`Does the following happen: <sentence>?`); no LLM
rewriting.

| Item set | Span | Expected |
|---|---|---|
| Positive | the sentence's own GT span | yes |
| Negative, same video | a seeded span of the same length in the same video, ≥ 2 s from this sentence's GT span (skip if none fits); flag whether it overlaps another UCA span | no |
| Negative, other sentence | a sentence from a video of another category, over this GT span | no |

Spans shorter than `min_span_s` are widened; spans longer than `max_span_s` are split into consecutive
zooms, and the item's answer is `yes` if any part says yes (what an agent would do). Count every call.

Three arms per vision model V ∈ {Gemini, Qwen}, each using V's caption set:

| Arm | Input | Answered by |
|---|---|---|
| A. Captions only | The captions of windows overlapping the span, rendered exactly as `get_timeline` renders them (coverage notes included), plus the question | Planner models as text: Gemini, and Qwen3-VL text-only when :8000 is up |
| B. Zoom only | The clip + question. **No captions** | V, through `zoom_in`'s own code (frames, region, prompt, cache) |
| C. Combined | A's and B's answers, no extra call | Rules: `zoom-first` (B unless B is unclear, then A), `and`, `or` |

Prompt for arm A: `docs/prompts/zoom_eval_captions_v1.md`, same answer schema as zoom.

Settings:
- Qwen (free): upscale {1, 2} × `max_frames` {16, 32} × region {whole, crop}. For "crop", the region is the
  union of person-track boxes overlapping the span (whole frame if none).
- Gemini: `media_resolution` {LOW, MEDIUM} × region {whole, crop}, at `max_frames` 32.
- Cost guard: before any Gemini call, estimate the cost of all Gemini calls not yet cached (arm A and arm B;
  count video tokens with the API's free token-count call on one clip per setting). If above $2 and no
  `--yes`, print the estimate per setting and the exact rerun command, and exit after the Qwen arms.

Report, per vision model × setting, with paired bootstrap 95% CIs by video (seed from config):
- yes-rate on positives, on each negative set, and the `unclear` rate, for arms A, B and C
- **rescue rate:** among positives where A says no or unclear, the share B gets right; **false-yes added:**
  among negatives where A says no, the share B turns into yes
- tokens, latency and $ per call; the frames charged
- 5 examples each of rescued positives and added false yeses, with evidence text and a preview path

Conclude in one sentence per vision model: which setting to use as default, and whether zoom adds anything
over captions. Write the chosen defaults into config. A setting that is skipped is marked as such, not
silently left out.

**G4. Tracks.** Person-track fragmentation before and after joining (count, median, p90, share < 4 s). Then
for each dev GT span: the distance from its start and end to the nearest person-track boundary within ±8 s,
next to the distance to the nearest window edge. Report medians and the share where the track boundary is
closer. This is a rough check (a GT boundary need not be a person's entry or exit); say so.

**G5. Output size and speed.** Over all G1 queries and a timeline and a track list per dev video: rendered
characters and estimated tokens (chars / 4, labelled as an estimate) per tool, p50/p90; p50/p99 latency
per tool (warm). Check the planner context estimate: system ~1.5k + schemas + 8 steps × the p90 outputs
must stay under 12k tokens; if not, lower the caps and say which.

**G6. Hand-try helper.** `python -m anveshan.tools try --video <id> --vision gemini` opens a small loop: type
`search_events query=...` etc., see exactly the rendered text the planner would see, with budgets enforced.
I'll use it myself on 3 questions; don't run it as a step.

## 5. Config (all values in `configs/default.yaml`, typed in `config.py`)

- `paths.evidence_clips: data/evidence_clips`, `paths.zoom_cache: data/zoom`.
- `models.vision` / `models.planner`: replace the stale Qwen2.5 entries with what is actually used
  (Qwen3-VL-8B-FP8 and Gemini). Keep the shape small; Stage 7 extends it.
- `tools:` with `prompt_version`, `search {k, max_k, show_score}`, `timeline {max_events}`,
  `zoom {prompt_version, max_frames, max_fps, min_span_s, max_span_s, frame_budget, max_calls, upscale
  {gemini, qwen}, gemini_media_resolution, crop_pad_frac, crop_long_side}`, `tracks {vehicle_classes,
  edge_frac, join_gap_s, join_dist_frac, min_len_s, max_tracks}`, `clip {ffmpeg, pad_s, max_len_s, crf}`,
  `eval {seed, n_boot, gemini_cost_confirm_usd: 2.0, …}`.
- Starting values, until G3/G5 say otherwise: `max_frames 32`, `max_fps 5`, `min_span_s 2`,
  `max_span_s 16`, `frame_budget 96`, `max_calls 4`, `join_gap_s 1.5`, `join_dist_frac 0.1`,
  `edge_frac 0.05`, `min_len_s 0.6`, `max_tracks 15`, `pad_s 1`, `max_len_s 60`, `crf 20`.

## 6. Outputs

- **Code:** `src/anveshan/tools/` (`context.py`, `errors.py`, `registry.py`, `schemas.py`, `render.py`,
  `search.py`, `timeline.py`, `zoom.py`, `tracks.py`, `clip.py`, `__main__.py`), client changes in
  `caption/clients.py`, `src/anveshan/eval/tool_eval.py`. Adjust names if the repo suggests better ones.
- **Prompts:** `docs/prompts/tools_v1.md`, `zoom_v1.md`, `zoom_eval_captions_v1.md`.
- **Tests** (synthetic; DB tests use the test database and skip when Postgres is down; no live models):
  - `search_events` equals `index.search.search` on a small synthetic index; scope violations are usage
    errors
  - timeline order, group collapse, truncation note, and coverage classes on dev-style (stored
    `gate_kept = false`) and test-style (missing rows) windows
  - frames function: the table 2 s → 10, 4 s → 20, 8 s → 32, 16 s → 32; budget charging, `max_calls`,
    and that the "fits" line matches what the budget really allows
  - zoom with a fake client: span widening, too-long span error, region crop box, Qwen playback rate =
    server fps, cache hit charges frames but $0
  - Stage 2 caption `request_settings()` and cache keys unchanged after the client change
  - track joining and edge/mid-frame endings on hand-made boxes
  - `cut_clip`: duration within ±1 frame, H.264 + yuv420p, second call doesn't re-encode
  - schema snapshots (OpenAI and Gemini) per tool, and `video` absent when scoped
  - golden render text per tool
  - `InfraError` is raised, never rendered; usage errors are rendered
  - metric functions (AUROC, rescue rate) on a hand-worked example
- **Docs:**
  - `docs/concepts/tool-design-for-llms.md`: schemas as prompts, error kinds, output caps and the token
    maths, handles, frame budgets, coverage gaps, track fragmentation and why Re-ID is out, ffmpeg seeking
    and keyframes, with real dev numbers from Part G and 3 interview questions
  - `docs/decisions/0016-agent-tools.md`: the tool set and what was left out, the measured G1–G5 results,
    the defaults chosen in G3, `show_score`, and open items (Re-ID, the serving fix)
  - Update the tool table in `docs/design.md` and Stage 5a in the Dec 16–31 plan

## 7. Order of work (no stop points)

1. Part A + config, with tests.
2. Parts B and C, with tests; then G1.
3. Part D (client change first, Stage 2 tests green), with tests.
4. Parts E and F, with tests.
5. G2, G4, G5; then G3 (Qwen arms first, then Gemini within the cost guard).
6. Docs; `uv run pytest` and `uv run ruff check` pass.
7. **Final report:** what was built, the G1–G5 headline numbers, every skipped step and why, any refused
   `--yes` command to rerun, every detail you decided yourself, and the files changed. Then ask before
   committing.

If this runs half a day over, cut in this order: G3's Gemini MEDIUM setting, the crop region in G3, G4's
boundary check, Part F (move it to 5b). Never cut G1, coverage gaps or the error kinds.
