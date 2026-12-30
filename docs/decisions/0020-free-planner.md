# 0020: Gemma 4 12B is the free (local) planner

- **Date:** 2026-12-27
- **Status:** Decided for Stage 7c. Measured on the RAG baseline only; tool calling isn't tested yet.
- **Number:** 0017 stays reserved for the Stage 7 agent decision.

## Context

We want to show how close a free model on our own GPU (RTX 5070 Ti, 16 GB) gets to the paid planners. Until now
the local planner was Qwen3-VL-8B, chosen because one model could then plan and zoom.

## Decision

`google/gemma-4-12B-it-qat-w4a16-ct` (Google's own 4-bit version), thinking off: planner `gemma4` in
`configs/default.yaml`, served with `serving/serve.sh gemma4-text`. Gemini stays the development planner.

## Evidence

All 617 dev questions (tuning and check videos), prompt v2, top 10, the same saved Gemini captions for every
planner. "Find" and "next" count from IoU 0.5.

| | Sonnet 5.5 | Gemini 3.8 Flash | Gemma 4 12B | Qwen3-VL-8B | Qwen3.5 9B |
|---|---|---|---|---|---|
| Find | 26.5% | 18.0% | 14.6% | 14.6% | 12.6% |
| Next | 11.4% | 7.0% | 7.0% | 5.3% | 7.0% |
| Never: correct "not found" | 78% | 96% | 95% | 92% | 92% |
| Wrongful "not found", levels 1-2 | 9% | 43% | 49% | 49% | 52% |
| All questions correct | 242 | 221 | 189 | 178 | 176 |

**Gemma against Qwen3-VL-8B** (paired, videos resampled):

- Finding moments: a tie. Find +0.0 points [-5.6, +5.8], next +1.8 [-1.1, +5.6]. Wrongful refusals: also a tie.
- Level 0 questions whose answer is "no" (32 questions): 78% against 50%, +28 points [+6, +52]. The only clear
  difference in accuracy.
- Reliability: 0 invalid answers and 3 retries, against 11 and 27. Slowest question 9.9 s, against 29.9 s;
  the median is slightly slower (3.0 s against 2.4 s).

So Gemma is chosen for reliability and fewer false "yes" answers, not for finding more moments.

**gpt-oss-20b** was also a candidate, but doesn't fit: 13.8 GiB once loaded, out of memory with every setting tried.

## Consequences and open points

- Gemma as planner and Qwen3-VL for `zoom_in` don't fit on the GPU together. An all-local agent needs either Gemma
  for zoom too (it reads images; untested here) or Qwen3-VL for both. To settle in Stage 7c.
- Tool calling with vLLM's Gemma parser is untested. If it proves unreliable, Qwen3-VL-8B is the fallback, at
  little cost in RAG accuracy.
- The prompt was chosen with Gemini, so the local models may do better with their own.

## Runs

Under `runs/answers/rag/<planner>/gemini-3.8-flash/dev/`, tuning then check:

- `gemini`: `20261226-205515_b97a33a`, `20261227-022237_b97a33a`
- `sonnet`: `20261227-020807_b97a33a`, `20261227-022234_b97a33a`
- `gemma4`: `20261227-043310_b97a33a`, `20261227-043503_b97a33a`
- `qwen` (Qwen3-VL-8B): `20261227-013319_b97a33a`, `20261227-045116_b97a33a`
- `qwen35`: `20261227-042800_b97a33a`, `20261227-043009_b97a33a`
