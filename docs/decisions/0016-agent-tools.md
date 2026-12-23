# 0016: Agent tools: four for the agent, cut_clip for people, a frame budget for zoom

- **Date:** 2026-12-21
- **Status:** Accepted and applied: `src/anveshan/tools/`, `tools:` and `models:` in `configs/default.yaml`,
  `docs/prompts/tools_v1.md`, `docs/prompts/zoom_v1.md`. The zoom defaults (G3) are **provisional**: the
  Gemini half of the zoom evaluation is waiting for `--yes`, and the Qwen half for the vLLM server.
- **Results:** `runs/tools/eval/dev/20261221-165803_bc12d68/summary.md` (G1, G2, G4, G5; G3's cost
  estimate and refusal). Live smoke test of G3 (2 UCA events, $0.086):
  `runs/tools/eval/dev/20261221-165857_bc12d68/summary.md`. Prompt: `docs/prompts/stage5a-tools-prompt.md`.
  Explainer: `docs/concepts/tool-design-for-llms.md`.

## Context

Stage 4 gave a searchable event index (recall@5 74.9% Gemini / 62.5% Qwen within one video). The agent
(Stage 7) needs tools over it and over the raw footage; the same tools go to MCP clients (Stage 5b) and the
web app (Stage 9). Two planners must use them: Gemini (function calling) and Qwen3-VL-8B through vLLM's
hermes parser, with identical tool text for a fair comparison.

## Decision

**The tool set.**

| Tool | Agent (eval) | MCP / API | What it does |
|---|---|---|---|
| `search_events(query, after?, before?, k?)` | yes | yes | Stage 4 search (gated windows, groups collapsed, reranked), best first |
| `get_timeline(from_s, to_s)` | yes | yes | events in time order, with coverage gaps marked |
| `zoom_in(from_s, to_s, question, region?)` | yes | yes | one question to the vision model about the real footage: yes / no / unclear + evidence |
| `list_tracks(from_s, to_s, kind?)` | yes | yes | tracked people / vehicles: first and last seen, how each track started and ended |
| `cut_clip(from_s, to_s)` | **no** | yes | frame-accurate, browser-playable evidence clip |

`video` is an argument only when unscoped (MCP / API); eval questions are about one video and the schema
has no `video`. `submit_answer` is not a tool here: the answer format is Stage 7's decision (0017).

**Design rules.**
- **The vision role fixes both the caption set and the zoom model** (`ToolContext.vision`), so a run can't
  mix Qwen captions with Gemini zoom by accident.
- **Handles, not keys**: `E1…` for events, `T1…` for tracks, per question.
- **Three error kinds**: usage errors and model-output errors are rendered to the planner (`error: …`, always
  with what to do instead); infrastructure errors (servers, database, ffmpeg) are raised to the harness and
  never shown, so they are scored as infrastructure failures, not wrong answers.
- **Short text out, typed data kept**: one line per event, seconds with one decimal; every truncation says so.
- **Descriptions are a versioned prompt** (`tools_v1.md`), numbers filled from config, recorded in every
  trace; the generated schemas are snapshot-tested, so any change shows up as a prompt change.
- **Search filters**: `after=t` keeps events whose window ends after t, `before=t` whose window starts before t.
- **Coverage**: a stretch with no captioned window is "not captioned" (gate or failed), shown as such;
  "[captioned, nothing notable]" only where a window was captioned with no events. One skipped window leaves
  a 4 s hole (8 s windows, 6 s stride).
- **Zoom budget in frames, not tokens** (tokens differ ~3x between Gemini LOW and Qwen at 2x for the same
  frames): `frames(span) = min(32, round(span × 5))`, 96 frames and 4 calls per question, spans 2–16 s.
  A cache hit is charged like a fresh call. Qwen clips play at vLLM's fixed 2 fps (time stretched, never
  asked for times); Gemini clips play at the sampling rate.
- **Spatial zoom**: `region` = a third of the frame, a track handle or `whole`; left out, it is the area
  where tracked people are in the span (whole frame if no one is tracked; `tools.zoom.default_region`,
  descriptions `tools_v2.md`, from G3). The crop is padded by 10% of the frame and enlarged to 640 px.
- **`show_score` off**: the reranker score is not shown to the planner (G2).
- **`list_tracks` reports boundaries, not identity**: no re-identification; fragments are joined as
  "possibly the same" by gap (≤ 1.5 s) and distance (≤ 10% of the diagonal).

## Results (dev)

- **G1, regression:** `search_events` returns exactly `index.search.search`'s keys and order for all 239 dev
  sentences × both caption sets (478/478), and equals Stage 4's reranked run's top 5 (478/478).
- **G2, reranker score** (rerun 2026-12-22): own video vs a video of another category, AUROC 0.942 Gemini /
  0.933 Qwen captions, but plain cosine does as well (0.949 / 0.941), and 90% precision needs a score of
  1.00 (recall 50% / 33%). The rule (AUROC ≥ 0.8) passes, but **`show_score` stays off** (Harsh,
  2026-12-23): the agent searches one video, where a wrong top-1 still scores a median 0.98 and the score
  separates a correct from a wrong top-1 only weakly (AUROC 0.60 / 0.65). It says "this video has something
  like it", not "this is the moment". Revisit for cross-video search (MCP/API).
- **G4, tracks:** person tracks 934 → 685 after joining; median 2.0 s → 3.0 s; share < 4 s 64% → 55%. A
  track boundary within ±8 s of a UCA boundary: 85%; median distance 0.70 s, the same as the nearest
  window edge (0.70 s); the track boundary is closer for 43% (chance, with GT times shifted at random: 33%).
  So tracks add a little timing information over window edges, not a lot.
- **G5, size and speed:** p90 rendered size ≈ 280 tokens (search), 946 (timeline over a whole video), 449
  (tracks); warm latency p50 3 / 22 / 44 ms (search with cached embeddings and reranker scores). Planner
  context estimate 1,500 + 1,304 schemas + 8 × (946 + 60) = **10,856 tokens**, under 12k: caps unchanged.
- **G3, zoom, 10 dev videos** (one per category; 50 events, 144 questions; Gemini only, vLLM down;
  `runs/tools/eval/dev/20261222-183231_eb9fd07`, $1.61, answers by question in `g3_answers.md`):

  | answered from | yes on true events | yes, same-video neg. | yes, other-sentence neg. |
  |---|---|---|---|
  | captions (Gemini text over the timeline) | 24% | 4.5% | 2% |
  | zoom LOW, people crop | **56%** [43, 69] | 2.3% | 4% |
  | zoom LOW, whole frame | 48% | 2.3% | 4% |
  | zoom MEDIUM, people crop | 46% | 0% | 2% |
  | zoom MEDIUM, whole frame | 46% | 2.3% | 4% |

  Zoom rescues 17 of the 38 true events the captions miss (LOW crop) and adds 2 false yeses in 83
  negatives. Chosen (Harsh, 2026-12-23): **LOW + people crop** as the default; MEDIUM dropped from the grid
  (no better, dearer). Many "no"s on true events are over-literal on long multi-part UCA sentences, so 56% is
  a lower bound for the agent's shorter questions. Only 2 of 44 same-video negatives avoid other UCA spans.
  Qwen zoom (and the people-crop default for Qwen) is untested until vLLM runs.

  Full dev (not run yet): with MEDIUM dropped, the Gemini upper bound is ≈ $9.4 (arm A $2.77 + LOW whole
  $3.37 + LOW crop $3.23; actual ≈ 60% of the bound in the 10-video run); needs `--yes`:
  `uv run python -m anveshan.eval.tool_eval run --steps g3 --run runs/tools/eval/dev/20261221-165803_bc12d68 --yes`.
  Qwen arms need `serving/serve.sh vl8b`.

## Consequences

- The RAG baseline (Stage 7) calls `tools.search.search_hits`, the same path as the tool (G1).
- Gemini zoom defaults are set from G3 (LOW, 32 frames, people crop). Qwen's (`upscale`, `max_frames`,
  crop) stay at their starting values until its G3 arms run.
- 187 of 229 same-video negatives overlap another UCA sentence's span (UCA covers videos densely), so G3
  also reports the "clean" subset.

## Open items

- **Serving:** the reranker failed to start beside other GPU use (it started alone at
  `--gpu-memory-utilization 0.12 --max-model-len 1024`); a `vl8b-agent` mode (tool calling, 16k context) and
  the shared-GPU recipe are a separate task.
- **Re-ID** (appearance-based joining) is out: it needs a Stage 1 rerun and works poorly on ~30 px people.
- **G3 Qwen arms** and the full-dev Gemini run are still to do (`--steps g3 --yes`, vLLM up).
