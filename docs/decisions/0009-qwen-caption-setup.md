# 0009: Qwen caption setup: 2x upscaled frames + prompt v2

- **Date:** 2026-12-15
- **Status:** Provisional (updated 2026-12-16). 2x + v2 is the working default; v1 is kept, and the final
  choice is made at the end-to-end QA evaluation (see Open question).
- **Spec:** `docs/prompts/stage3c-qwen-tuning-prompt.md`. Full results:
  `runs/captions/tuning/qwen/2026-12-15_1408/summary.md`.

## Context

Stage 2 captioned with one setup for both models (0007): 2 fps, native 320x240 frames, prompt v1.
On dev, Qwen3-VL-8B reached 60% of Gemini's caption recall. Stage 3c tuned Qwen one setting at a time
on 12 tuning videos (prompt, fps, resolution, sampling, max events), with a keep rule of recall gain
>= max(3 pts, 2x the run-to-run noise) = 8.1 pts, and events/window rising by <= 0.5.

## Decision

Qwen captions use **frames upscaled 2x (cubic, 640x480) and prompt v2** (`docs/prompts/caption_v2.md`:
list the people and vehicles in "scene"). Settings: `captioning.qwen.upscale`,
`captioning.qwen.upscale_interpolation`, `captioning.qwen.prompt_version`. Gemini is unchanged
(shared `captioning.prompt_version: 1`, native frames).

New captions go under a new tag (`qwen3vl8b-fp8-x2-v2`). Stage 2's v1 captions stay under
`captioning.qwen.stage2_tag` (`qwen3vl8b-fp8`); Stage 3a (its labels are on v1 captions) and the
Stage 3c tuning runner read that tag.

## Results

| Setup | Tuning videos (99 events) | Check videos (140 events) | GPU s per footage h |
|---|---|---|---|
| v1, native (Stage 2) | 0.444 / 0.485 (two runs) | 0.436 / 0.414 (two runs) | ~140 |
| 2x, v1 | 0.515 / 0.525 (two runs) | — | ~420 |
| **2x, prompt v2** | **0.556** | **0.521** | 420–555 |
| Gemini v1 | — | 0.686 | — |

- Check videos: +9.6 pts vs the v1 average [+3.3, +16.7]; Qwen reaches 76% of Gemini (was 60%).
- Noise-averaged on tuning videos: 2x alone +5.6 [−0.5, +11.2]; 2x + v2 +9.1 [+1.4, +16.0].
- No single change passed the keep rule in its round; 2x was a near miss (+7.1), and the combination
  was a follow-up chosen after seeing those results, then confirmed on the untouched check videos.

## Full dev set (Stage 3b rerun, `runs/captions/metrics/metrics/20261215-221557_2292bf6`)

| Metric (32 dev videos) | Qwen v1 | Qwen 2x + v2 | Gemini |
|---|---|---|---|
| Caption recall (239 events, judged) | 0.439 | **0.536** | 0.720 |
| Caption recall on anomaly events (41, judged) | 14/41 | 16/41 | 28/41 |
| Anomaly-event recall (41; the model's own `anomaly` flag) | **28/41** | **23/41** | 30/41 |
| Hallucination flagged / quiet windows | 13/175 | 12/175 | 6/175 |
| Events per window | 1.43 | 1.63 | 1.44 |
| Normal-video false alarms | 0 | 0 | 0 |

Qwen − Gemini caption recall: −28.0 [−36.4, −19.8] with v1, −18.4 [−28.6, −10.1] with 2x + v2.
The tuning videos are part of dev, so the dev gain is slightly optimistic; the check videos alone gave +9.6.

## Open question: which variant to keep

Both variants stay on disk and are one config switch apart (`captioning.qwen.tag`, `prompt_version`,
`upscale`; v1 = `qwen3vl8b-fp8`, prompt 1, upscale 1). They are not chosen between on caption metrics:

- 2x + v2 describes clearly more (+9.7 pts caption recall over 239 events, confirmed on held-out
  check videos), which is what search and agent answers mostly depend on.
- Its anomaly flag hit fewer anomaly events (23 vs 28 of 41). The sample is small and the flag is
  noisy: the same setup hit 27/41 summed over its tuning and check runs, so most of the gap is
  within run-to-run variation. Treat it as a watch item, not evidence against 2x + v2.
- It costs 3–4x the GPU time per footage hour.

**Decide at the end-to-end QA evaluation:** build the index from each variant and compare agent
answers. How much the flag matters depends on the design: if alerts or tools filter on
`anomaly: true`, measure the flag on more data (not the test split) or add a dedicated anomaly
check; if the agent searches caption text, caption recall dominates. Until then, downstream code
must read the caption tag from config so either variant can be rebuilt.

## Consequences

- About 3–4x the GPU time per footage hour (the 2x clip is ~2700 prompt tokens vs ~715).
- Events/window rose 1.66 → 1.99 on the check videos (within the 0.5 limit); failed windows 16 of 372
  vs 9–13; hallucination flags and normal-video false alarms unchanged.
- Stage 3b metrics and the viewer follow `captioning.qwen.tag`. Dev was recaptioned with 2x + v2 on
  2026-12-15 (`runs/captions/models/qwen3vl8b-fp8-x2-v2/W8_S6/dev/20261215-213814_2292bf6`: 17 of 675 windows
  failed, all whitespace loops, 7 of them in `Normal_Videos_944_x264`; 502 vs 137 s per footage hour).
- Native clips and Stage 2's cache keys are unchanged; upscaled clips live in `fps2_x2/` and their
  cache key adds scale and interpolation.
