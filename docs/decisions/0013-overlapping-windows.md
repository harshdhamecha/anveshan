# 0013: Overlapping windows: keep every event, link repeats with `group_id`, collapse at query time

- **Date:** 2026-12-18
- **Status:** Accepted and applied: `src/anveshan/index/grouping.py`, the `event_groups` table, and
  `collapse` in `src/anveshan/index/search.py`; `group_min_similarity: 0.9` for bge-large.
- **Spec:** `docs/prompts/stage4-indexing-prompt.md`. Results: `runs/index/build/<tag>/W8_S6/dev/*/grouping_bge-large.md`,
  `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`. Explainer:
  `docs/concepts/overlapping-windows-and-grouping.md`.

## Context

The 8 s windows start every 6 s, so neighbouring windows share 2 s, and a 30 s action is captioned in
about 5 windows. Without handling, a search returns the same action several times and pushes other
moments out of the top 5.

## Decision

- **Every raw event stays in the index.** Nothing is merged or deleted. `is_duplicate` (repeats inside
  one window) is stored but never used to drop rows: it ignores `who`, so it marks different people
  doing the same thing as duplicates.
- **Event time is the whole window.** `phase` only orders events inside a window.
- **Grouping rule:** link two events from the same video and caption set, in windows whose indices
  differ by exactly 1, with cosine ≥ `group_min_similarity`. The most similar pairs are linked first,
  and each event links to at most one event in the previous window and one in the next. Chains share a
  `group_id`: the key of the chain's first event.
- **Groups are computed separately for the gated and the full window sets**, so a skipped window breaks
  the chain, as it would in production.
- **Collapse at query time:** each group is shown once, as its best-scoring event with its own 8 s
  window. Collapse happens before cutting to `k`. Each result reports how many repeats it hides.

## Results (dev, bge-large, threshold 0.9)

| Captions | Events → groups (all windows) | Gated | Longest group |
|---|---|---|---|
| Gemini | 975 → 906 (69 links) | 909 → 855 | 6 (Shooting046, 36 s at an ATM) |
| Qwen x2-v2 | 1,075 → 964 (111 links) | 1,006 → 922 | 7 (Burglary079, 44 s at an SUV) |

- All 10 random Gemini links are true repeats (0.907–0.961). Qwen's links are also correct but
  higher (several at 0.99–1.00), because its captions are shorter and more generic.
- Effect on search (gated, r@5): collapse on vs off is a tie everywhere (Gemini one video 70.1% vs
  69.5%). Top-5 slots that repeat an earlier result (cosine ≥ 0.85) fall only from 24.6% to 20.8%
  (Gemini, one video).

## Alternatives considered

- **Delete or merge repeats at build time:** loses information that can't be recovered, and a merged
  event has no honest time span.
- **Group by text similarity alone, across any windows:** would merge different people doing the same
  action at different times. Adjacent windows plus one link per side avoids that.
- **A lower threshold:** would merge more repeats, but no threshold sweep was in scope (the
  0.9 came from earlier dev experiments).

## Consequences

- **At 0.9, grouping is conservative.** Precision looks high, but most repeats in the top 5 are
  near-duplicates just under 0.9, or the same person in non-adjacent windows. If Stage 5's agent is
  bothered by repeats, a threshold check (e.g. 0.85) is the first thing to try, with the same link-sample
  review.
- Qwen's generic captions ("a person in dark clothing walks on the sidewalk") are where two different
  people would wrongly merge; watch that before lowering the threshold for Qwen captions.
- `group_min_similarity` is per embedding model and must be set before grouping with a new model.
