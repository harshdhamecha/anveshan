# 0014: Retrieval evaluation: search recall@5 on described events, group rule, with end-to-end beside it

- **Date:** 2026-12-18
- **Status:** Accepted and applied: `src/anveshan/eval/retrieval.py`, `eval.retrieval` in
  `configs/default.yaml`. Updated 2026-12-18: the default setting is reranked (0015); follow-up
  experiments in `src/anveshan/eval/retrieval_experiments.py`.
- **Spec:** `docs/prompts/stage4-indexing-prompt.md`. Results: with reranking
  `runs/index/eval/dev/20261218-130518_e925b92/summary.md`; before reranking
  `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`; where misses come from
  `runs/index/experiments/diagnostics/dev/20261218-124719_e925b92/summary.md`. Explainer:
  `docs/concepts/retrieval-metrics.md`.

## Context

Search quality and caption quality are different questions. If a sentence was never described by any
caption, no search can find it; counting that as a search failure would blame the index for the
captioner. Stage 3b's judge already says, for each of the 239 dev UCA sentences, whether the captions
describe it and which caption (`matched_event`).

## Decision

- **Queries:** the 239 dev UCA sentences. **Scopes:** within the event's own video, and across all 32
  videos.
- **Correct result:** the judge's matched caption, mapped to an `event_key` by replaying
  `format_captions`' numbering (checked against `n_caption_events` on every item).
  - **Group (headline):** the returned event is in the matched caption's group and its window overlaps
    the true event by ≥ min(1 s, duration).
  - **Strict:** the returned event is the matched caption. Always reported beside group.
- **Scores:**

| Score | Events counted |
|---|---|
| Caption recall | all 239 |
| **Search recall@5 (headline)** | described events only |
| End-to-end recall@5 | all 239 (undescribed = miss) |
| Time-only recall@5 | all 239 (any caption whose window overlaps) |

  Plus recall@1/@10 and MRR@10, and a random-ranking baseline (1,000 shuffles, same candidates, same
  collapse and hit rules) beside every recall.
- **Gated runs use gated labels:** "described" comes from judging only the kept windows' captions. That
  needed 39 new judge calls for Qwen x2-v2 ($0.12); Gemini's gated labels match Stage 3c's run exactly.
- **Uncertainty:** paired bootstrap over videos, 2,000 resamples, 95% intervals; a tie when the interval
  includes 0.

## Results (dev, gated, bge-large, flat, collapse on)

| Captions | Search r@5 one video / all | End-to-end r@5 one video / all |
|---|---|---|
| Gemini, reranked (default since 0015) | **74.9% / 49.1%** | 52.3% / 34.3% |
| Gemini, no rerank | 70.1% / 42.5% | 49.0% / 29.7% |
| Qwen x2-v2, reranked | **63.3% / 31.2%** | 33.9% / 16.7% |
| Qwen x2-v2, no rerank | 62.5% / 32.0% | 33.5% / 17.2% |

The bullets below are from the no-rerank run; with reranking the conclusions hold (gate: all ties;
keyword 17–35 and hybrid 6–16 points behind; collapse and joined text: ties).

- **Gate cost:** every gated − ungated interval includes 0 (largest: Gemini end-to-end −1.7 points
  [−3.8, 0.0]).
- **Keyword** (Postgres full-text, any word, `ts_rank_cd`, *not BM25*): 16–29 points worse. **Hybrid**
  (RRF, k = 60): 5–10 points worse (tie for Qwen one video). Neither adds anything.
- **Joined window text:** +5 to +8 points within one video (significant for Qwen only), but on an
  easier task (random r@5 42% for windows vs 25% for events).

## What the single-caption rule misses (diagnostics, 2026-12-18)

Only the judge's one matched caption (and its repeats at the right time) is correct. Measured on the
no-rerank default:

- Of 96 described Gemini events missed in the top 5 across all videos, **48% are in the top 5 when
  searching their own video**, and in **65%** the first result is from another video, often a genuinely
  matching caption ("A car passed by." matches cars in many videos).
- Of 50 one-video misses, **42%** have a top-5 result from the right moment, i.e. another caption of it.
- Short queries suffer most: Gemini across all videos, r@5 is 16% for ≤ 6 words and 53% for > 10 words.
- In the reranked run's failure sample, 4 of 10 misses are other correct answers.

So **the all-videos numbers are a lower bound**, and within-one-video numbers are the fairer guide. A
relevance-judged top 5 (the judge rates each returned caption) would fix this for about $3. It was
deferred: within one video, the case the agent will mostly use, the rule is roughly fair, and Stage 6's
question set will test relevance more realistically. UCA sentences are also annotators' descriptions,
not investigators' questions; in this design the agent writes the search query, so query style is a
Stage 5/6 question.

## Alternatives considered

- **IoU-based scores:** they measure the time span an answer gives, which belongs to the agent stage.
- **Strict as the headline:** it calls a repeat in the neighbouring window a miss, although for an
  investigator it's the right moment. Group adds 1.8–2.4 points over strict.
- **Recall over all events as the headline:** mixes caption and search quality; it's reported as
  end-to-end instead.
- **"Right window" (time-only) as the headline:** too easy. Within one video a random ranking already
  gets 55% (vs 25% for the group rule), so it can't separate a good ranking from a lucky one. It stays as
  a reported score.
- **Relevance-judged top 5 now:** deferred (above).

## Consequences

- Across videos, search now loses more than captioning (Gemini: 30% undescribed, then 57% of described
  events missed in the top 5). The next gains are in text and context (scene, generic captions), not
  in the index.
- The judge's `matched_event` is one caption: when two captions describe the event equally well, strict
  depends on which one the judge named. The group rule softens this only within a chain.
- Labels are tied to judge v3 and the caption tags. A new caption tag needs new labels (gated and ungated)
  before its retrieval numbers mean anything.
