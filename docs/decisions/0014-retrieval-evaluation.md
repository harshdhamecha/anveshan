# 0014: Retrieval evaluation: search recall@5 on described events, group rule, with end-to-end beside it

- **Date:** 2026-12-18
- **Status:** Accepted and applied: `src/anveshan/eval/retrieval.py`, `eval.retrieval` in
  `configs/default.yaml`.
- **Spec:** `docs/prompts/stage4-indexing-prompt.md`. Results:
  `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`. Explainer: `docs/concepts/retrieval-metrics.md`.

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
| Gemini | **70.1% / 42.5%** | 49.0% / 29.7% |
| Qwen x2-v2 | **62.5% / 32.0%** | 33.5% / 17.2% |

- **Gate cost:** every gated − ungated interval includes 0 (largest: Gemini end-to-end −1.7 points
  [−3.8, 0.0]).
- **Keyword** (Postgres full-text, any word, `ts_rank_cd`, *not BM25*): 16–29 points worse. **Hybrid**
  (RRF, k = 60): 5–10 points worse (tie for Qwen one video). Neither adds anything.
- **Joined window text:** +5 to +8 points within one video (significant for Qwen only), but on an
  easier task (random r@5 42% for windows vs 25% for events).

## Alternatives considered

- **IoU-based scores:** they measure the time span an answer gives, which belongs to the agent stage.
- **Strict as the headline:** it calls a repeat in the neighbouring window a miss, although for an
  investigator it's the right moment. Group adds 1.8–2.4 points over strict.
- **Recall over all events as the headline:** mixes caption and search quality; it's reported as
  end-to-end instead.

## Consequences

- Across videos, search now loses more than captioning (Gemini: 30% undescribed, then 57% of described
  events missed in the top 5). The next gains are in text and context (scene, generic captions), not
  in the index.
- The judge's `matched_event` is one caption: when two captions describe the event equally well, strict
  depends on which one the judge named. The group rule softens this only within a chain.
- Labels are tied to judge v3 and the caption tags. A new caption tag needs new labels (gated and ungated)
  before its retrieval numbers mean anything.
