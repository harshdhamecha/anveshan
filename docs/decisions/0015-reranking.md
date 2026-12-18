# 0015: Reranking: Qwen3-Reranker-0.6B rescores the top 20, on by default

- **Date:** 2026-12-18
- **Status:** Accepted and applied: `index.rerank` in `configs/default.yaml` (`enabled: true`),
  `src/anveshan/index/rerank.py`, the reranking step in `search()`, `--rerank / --no-rerank` on
  `anveshan.index search` and `anveshan.eval.retrieval eval`.
- **Results:** `runs/index/experiments/rerankers/dev/20261218-124443_e925b92/summary.md` (every setting),
  `runs/index/eval/dev/20261218-130518_e925b92/summary.md` (main eval with reranking). Explainer:
  `docs/concepts/reranking.md`.

## Context

Vector search (decision 0012) finds the matched caption in the top 5 for 70% of described events within one
video, but in the top 20 for 95% (Gemini captions). The misses in ranks 6–20 are mostly near-ties between
similar captions. A bi-encoder compares the query and a caption only through one vector each; a
cross-encoder reads both together and can weigh details ("two black cars and a white car" vs "a black
sedan").

## Decision

- **Second stage: `Qwen/Qwen3-Reranker-0.6B`** rescores the vector search's **top 20 raw candidates**;
  repeats are collapsed afterwards and the list cut to k. Instruction: the model's default
  (*"Given a web search query, retrieve relevant passages that answer the query"*).
- **On by default** (`index.rerank.enabled: true`). `--no-rerank` turns it off per command. If the
  server isn't running, search fails with a message saying so (no silent fallback).
- **Served by vLLM over HTTP** (`/v1/score`), like every model here:

  ```bash
  vllm serve Qwen/Qwen3-Reranker-0.6B --runner pooling --port 8002 --max-model-len 1024 \
      --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}'
  ```

  vLLM ships no prompt template for it, so `rerank.py` builds Qwen's yes/no prompt itself, once
  (tested).
- **Scores are cached in Postgres** (`rerank_cache`) by model and a hash of the exact texts sent.

## Results (dev, gated, group rule, after bge-large)

| Captions | Scope | No rerank r@5 / r@1 | **Qwen3-Reranker, top 20** | bge-reranker-v2-m3, top 20 |
|---|---|---|---|---|
| Gemini | one video | 70.1% / 33.5% | **74.9% / 38.3%** (+4.8 [−0.6, +10.3]) | 73.7% / 34.1% |
| Gemini | all videos | 42.5% / 20.4% | **49.1% / 21.6%** (+6.6 [+2.2, +11.3]) | 44.9% / 15.0% |
| Qwen | one video | 62.5% / 28.9% | 63.3% / 25.8% (+0.8, tie) | 64.8% / 25.0% |
| Qwen | all videos | 32.0% / 17.2% | 31.2% / 11.7% (−0.8, tie) | 31.2% / 4.7% |

- **Qwen3-Reranker vs bge-reranker-v2-m3:** r@5 ties everywhere, but Qwen3 puts the right caption first
  more often across videos: r@1 +6.6 [+0.9, +14.5] (Gemini) and +7.0 [+2.2, +13.7] (Qwen captions).
  bge-reranker often ranks another video's caption first (Qwen captions, all videos: r@1 falls to 4.7%).
  It is also twice the size (2.3 GB vs 1.2 GB).
- **Top 20 beat top 50** for both rerankers (mean r@5 54.6% vs 53.5%): more candidates, more
  distractors.
- **The default instruction beat a CCTV-specific one** (mean r@5 54.6% vs 52.5%), as with
  Qwen3-Embedding's instructions (0012).
- **With reranking, the first stage matters less:** Qwen3-Embedding + reranker reaches 74.3% / 47.3%
  (Gemini), close to bge-large + reranker.
- **Gains come from Gemini's captions.** Qwen's are too generic for the reranker to separate.
  Captioning is planned on Gemini (0009 is provisional until the test split).

## Alternatives considered

- **Off by default:** proposed first because of GPU memory and Qwen's lack of gain; rejected, since it
  never hurts r@5 beyond ties and helps the planned caption model.
- **bge-reranker-v2-m3:** equal r@5, worse r@1, larger.
- **Reranking more candidates (50):** slightly worse.

## Consequences

- **Tuned on dev:** 2 rerankers × 2 instructions × 2 cut-offs were tried and the best is reported. The
  gain is optimistic until the test split confirms it with these settings fixed.
- **GPU scores are not bit-reproducible.** The same pair scored in a different batch moves by > 0.01 in
  6.6% of pairs (> 0.05 in 0.5%), enough to flip near-ties (one event moved between two runs). The
  Postgres cache makes reruns deterministic.
- **It doesn't share the GPU with `vl8b` as `serve.sh` runs it.** Measured on the RTX 5070 Ti (16 GB):
  `vl8b` alone at 0.92 loads 10.07 GiB of weights and gets 13,312 KV tokens. With the reranker running
  (2.2 GB at `--kv-cache-memory 200000000 --max-model-len 1024`), `vl8b` fails to start at 0.75, at 0.86,
  and at 0.86 with `--max-model-len 4096 --max-num-seqs 8`: vLLM counts the other process's memory
  against its share, leaving no KV cache. Options, untested: give `vl8b` a fixed `--kv-cache-memory`
  instead of a share, run them at different times, or, with captioning on Gemini, keep `vl8b` off the GPU
  at query time. The Stage 5 planner (`serve.sh planner`, also 0.92) raises the same question.
- A miss whose caption lacks the query's detail (a knife, a stabbing) can't be fixed by any ranker; that
  is a captioning limit.
