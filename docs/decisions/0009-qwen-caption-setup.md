# 0009: Qwen caption setup: 2x upscaled frames + prompt v2

- **Date:** 2026-12-15
- **Status:** Accepted. Confirmed on the 20 check videos; the 4x GPU time was accepted for the recall gain.
- **Spec:** `docs/prompts/stage3c-qwen-tuning-prompt.md`. Full results:
  `runs/tuning/qwen/2026-12-15_1408/summary.md`.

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

## Consequences

- About 3–4x the GPU time per footage hour (the 2x clip is ~2700 prompt tokens vs ~715).
- Events/window rose 1.66 → 1.99 on the check videos (within the 0.5 limit); failed windows 16 of 372
  vs 9–13; hallucination flags and normal-video false alarms unchanged.
- Stage 3b metrics and the viewer follow `captioning.qwen.tag`: dev must be recaptioned with
  `python -m anveshan.caption --model qwen --split dev` before rerunning them.
- Native clips and Stage 2's cache keys are unchanged; upscaled clips live in `fps2_x2/` and their
  cache key adds scale and interpolation.
