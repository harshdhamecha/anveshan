# Overlapping windows and grouping repeats

Captions come from 8 s windows that start every 6 s, so each window shares 2 s with the next. A long
action is therefore captioned several times. Grouping links those repeats so search can show the action
once.

- Code: `src/anveshan/index/grouping.py`, `collapse_hits` in `src/anveshan/index/search.py`
- Decision: `docs/decisions/0013-overlapping-windows.md`
- Link samples: `runs/index/build/<tag>/W8_S6/dev/*/grouping_bge-large.md`

## Why windows overlap

With 8 s windows and a 6 s stride, an event up to 2 s long always fits entirely inside some window. The
price: a 30 s action appears in about 5 windows. Shooting046 (Gemini) has the same caption six times in a
row:

```
w4 24–32 s  a person in a blue and white striped shirt … operates the ATM on the left
w5 30–38 s  … stands in front of and operates an ATM machine, at the leftmost ATM   (← 0.933)
w6 36–44 s  …                                                                         (← 0.969)
…  w9 54–62 s                                                                         (← 0.941)
```

## The grouping rule

1. Only events from the **same video**, in **neighbouring windows** (index differs by exactly 1).
2. Only pairs with cosine **≥ 0.9** (bge-large; `group_min_similarity`).
3. **Most similar pairs first; at most one link backwards and one forwards per event.**
4. Linked chains share a `group_id` (the key of the chain's first event).

Rule 3 is what protects two different people doing the same thing. In the test
(`tests/test_index_embed_grouping.py`), window 0 has two people doing the same action and window 1 has the
same two. Each person links to their own best match, so you get two chains, not one blob.

**Gated chains break at gaps.** Groups are computed separately for the gated window set. On Shooting046 the
gate dropped windows 3–4 and 6–8, so the gated set has no 6-event chain: 5 and 9 aren't neighbours. That
matches production, where the skipped windows are never captioned.

## Collapse at query time

Nothing is deleted. At search time, each group is shown once, as its best-scoring event with its own
window, and the result says how many repeats it hides. Collapsing happens **before** cutting to k, so
you still get k different results.

Query *"a man in a striped shirt uses the ATM"*, Shooting046, all windows:

| Collapse off | Collapse on |
|---|---|
| 90–98 s, 114–122 s, 126–134 s, 108–116 s, 36–44 s | 90–98 s, 114–122 s (+3 repeats), 36–44 s (+5), **18–26 s** (+2), **72–80 s** (+2) |

## Dev numbers (bge-large, 0.9)

| Captions | Events → groups | Links | Longest |
|---|---|---|---|
| Gemini | 975 → 906 | 69 | 6 |
| Qwen x2-v2 | 1,075 → 964 | 111 | 7 |

- All 10 random Gemini links are real repeats.
- **But at 0.9, grouping is cautious.** Collapse on vs off is a tie on recall, and top-5 slots that
  repeat an earlier result (cosine ≥ 0.85) only fall from 24.6% to 20.8% (Gemini, one video). The same
  person at the same ATM still forms 4 groups, because the chain breaks wherever neighbours dip under
  0.9.
- Qwen's captions are shorter and more generic, so its links are tighter (several at 0.99–1.00), and
  that's where two different people could wrongly merge.

## Interview questions

1. **Why keep every raw event instead of de-duplicating at build time?**
   Merging is lossy and irreversible; a merged event has no honest time span, and a wrong merge hides a
   second person. Linking plus query-time collapse keeps the data and lets you change the rule later.
2. **How do you stop grouping from merging two people doing the same thing?**
   Restrict links to neighbouring windows and allow one link per side, most similar first, so each
   person's caption chains to its own best match.
3. **Your collapse barely changes the results. What do you check?**
   How many repeats the top k still contains below the threshold or across non-adjacent windows, and
   review sampled links at a lower threshold before changing it.
