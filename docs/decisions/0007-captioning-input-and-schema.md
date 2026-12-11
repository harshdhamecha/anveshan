# 0007: Captioning input, output schema and models

- **Date:** 2026-12-11
- **Status:** Accepted for dev. Quality is still to be judged: by reading the captions in the
  viewer, and later by retrieval eval.
- **Closes:** the open question in 0003 (frames per window and token budget).

## Context

Stage 2 turns each Stage 1 window into structured events that the index can search. The
following choices had to be fixed, because every one of them changes the output and so is part of
the caption cache key:

- what the model sees: frames, resolution and window grid;
- what it returns: the schema and prompt;
- which models produce it.

The full spec is in `docs/prompts/stage2-captioning-prompt.md`.

## Decision

**Input**
- **Grid:** 8 s windows with a 6 s stride (8/6), from Stage 1 `windows_W8_S6.parquet`
  (`yolo11m`). The gate eval found that 8/6 sends about as many seconds to the vision model as
  4/3, with higher recall (0.996 vs 0.987) and half as many windows. 4/3 stays available through
  `--window 4 --stride 3`.
- **Frames:** 2 fps at native resolution (UCA is 320×240), so a full window is 16 frames. Each
  window becomes its own H.264 clip that plays at 2 fps and has no audio:
  `data/clips/model/W8_S6/fps2/`. Both models get the same clip bytes.
- **Gate on dev:** none. Every window is captioned. The gate is chosen later from these results;
  `--gate config` applies the `gate:` block.

**Checked: each model sees all 16 frames**

| | How it was checked | Result |
|---|---|---|
| Qwen3-VL via vLLM 0.34.0 | Prompt tokens for clips with 4, 8, 16 and 32 frames | 187, 363, 715, 1425 tokens: linear in the frame count, so no frames are dropped |
| Gemini | Video tokens with `VideoMetadata(fps=2)` | 16 frames × 63 = 1008 tokens at LOW resolution |

- **Qwen:** vLLM's loader resamples video to its default 2 fps, and the server rejects
  per-request overrides. So the clip's own rate must equal that default:
  `captioning.fps == qwen.server_video_fps`, enforced by the CLI. Qwen merges frames in pairs
  (temporal patch 2), so 16 frames become 8 time steps.
- **Gemini:** without the fps metadata the API samples 1 fps and sees only 8 frames (504 tokens).
  At HIGH resolution a frame costs 266 tokens.

**Output**
- **Schema:** `{scene, events[≤5]: {who, action, objects, where, phase, anomaly}}`.
  `phase` is `early`, `middle` or `late`: the third of the actual window the action mostly falls
  in. It is converted to a time interval when the captions are consolidated.
- **Enforcement:** the JSON schema goes to each API's structured-output mode. Output is also
  checked with Pydantic, with one retry on invalid output; failures are recorded, not raised.
- **Prompt:** `docs/prompts/caption_v1.md`. The model gets no timestamps, detections or
  neighbouring windows.
- **Limits:** `max_tokens` 768.

**Models**
- **Qwen:** `Qwen/Qwen3-VL-8B-Instruct-FP8` on local vLLM, with the model's default sampling.
- **Gemini:** `gemini-3.8-flash`, LOW media resolution, `thinking_budget: 0`. The `MINIMAL`
  thinking level is rejected by this model, and 0 still allows a little thinking. Prices: $0.75
  input and $3.75 output per million tokens.

**Qwen whitespace guard**

vLLM's JSON grammar allows unlimited whitespace. Qwen sometimes emits only whitespace until it
reaches `max_tokens`, which takes about 23 s per attempt.
- **Rejected: the server flag.** Banning whitespace server-side (xgrammar
  `disable_any_whitespace`) made Qwen return `events: []` for all 120 windows tested, so it is
  not used.
- **Adopted: a client-side guard.** The client streams the response and abandons an attempt
  after `max_whitespace_run: 64` whitespace characters in a row; the attempt then gets its one
  retry.

## Results: full dev run, 32 videos, 675 windows, 1.12 h of footage

| | Qwen3-VL-8B-FP8 | Gemini 3.8 Flash |
|---|---|---|
| Valid first try / after retry / failed | 607 / 56 / 12 | 675 / 0 / 0 |
| Events per window (mean) | 1.43 | 1.44 |
| Windows with zero events | 32% | 27% |
| Windows with an anomaly | 9.7% | 15.9% |
| Within-window duplicates (rate / windows affected) | 11.5% / 86 | 0.5% / 5 |
| Prompt tokens per window | 998 | 1295 |
| Output tokens mean / p99 | 131 / 389 | 136 / 310 |
| Thinking tokens mean / median / p99 | – | 37 / 0 / 419 |
| Phase split (early / middle / late) | 57 / 29 / 14% | 43 / 37 / 20% |
| Latency p50 / p99 | 3.0 s / 10.2 s | 3.7 s / 7.2 s |
| Run time per footage hour | 137 s | 294 s |
| Cost | local GPU | $1.09 ($0.97 per footage hour) |

**Notes on these results**
- **Run time** is for the two models running at the same time; concurrency was 16 for Qwen and
  8 for Gemini.
- **Qwen failures.** Every Qwen retry and failure was a whitespace loop: 68 windows looped on the
  first try (10%), and 12 looped twice.
- **Anomaly agreement.** Of the 663 windows both models captioned, the models agree on the
  anomaly flag in 591. Both flag 48. Qwen alone flags 16 and Gemini alone flags 56.
- **Phase field.** Both models put "early" first and "late" last, Qwen more strongly. Whether the
  phase is useful for localisation is a question for the retrieval eval.

## Consequences

- **Projected cost for the 122 eval videos** (3.9 h, see 0004): Gemini about $3.80. Run time
  about 9 min for Qwen and 19 min for Gemini at these concurrency settings.
- **Re-running after server changes.** The cache key holds every request-side input but can't
  see server-side vLLM flags. After changing `serving/serve.sh`, re-run with `--force`.
- **Prompt changes** become `caption_v2.md`; the prompt version and file hash are in the key.
- **Counting tokens.** Gemini's `count_tokens` ignores media resolution: it counts about 1605
  tokens per window where 1295 are billed. The pre-run cost guard therefore overestimates, which
  is the safe direction.
