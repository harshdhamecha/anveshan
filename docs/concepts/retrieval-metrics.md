# Retrieval metrics: recall@k, MRR, the group rule, random baselines

How do we score search on dev? Each of the 239 UCA sentences becomes a query, and the judge (Stage 3b)
already told us which caption, if any, describes it.

- Code: `src/anveshan/eval/retrieval.py`
- Decision: `docs/decisions/0014-retrieval-evaluation.md`
- Results: `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`

## Separating captioning from search

```
239 events ──(captioning + judge)──> described? ──(search)──> correct caption in the top k?
```

| Score | Counted over | Measures |
|---|---|---|
| Caption recall | all 239 | captioning |
| **Search recall@5** | described events only | search (headline) |
| End-to-end recall@5 | all 239 (undescribed = miss) | both together |
| Time-only recall@5 | all 239 | any caption from the right moment |

If no caption describes an event, no search can find it; counting it against search would blame the index
for the captioner.

## What counts as correct

The judge's `matched_event` is a number in its input ("caption 3"), so we replay the numbering to find the
event's key, and check the count against `n_caption_events` on every item.

- **Strict:** the returned event *is* the matched caption.
- **Group (headline):** the returned event is in the matched caption's group **and** its window overlaps
  the true event by ≥ min(1 s, duration). A repeat in the next window counts, but only if it is still at
  the right moment.

## recall@k and MRR, worked by hand

Three described events; rank of the first correct result: **2**, **none in top 10**, **1**.

```
recall@1  = [2≤1, miss, 1≤1] = [0, 0, 1] → 1/3 = 0.333
recall@5  = [1, 0, 1]                    → 2/3 = 0.667
MRR@10    = (1/2 + 0 + 1/1) / 3          → 0.500
```

MRR rewards ranking the right answer first: rank 2 gets half credit. End-to-end over 4 events (the
fourth undescribed) would be recall@5 = 2/4 = 0.5.

## Random baseline

Each recall has a random-ranking baseline: the expected score if the same candidates were shuffled, with
the same collapse and hit rules (1,000 shuffles). It tells you how easy the task is.

| | Gemini search r@5 | Random |
|---|---|---|
| One video | 70.1% | 24.6% |
| All videos | 42.5% | 0.6% |

Within one video, random already finds a quarter, because a video has only ~30 events. Ranking windows
instead of events makes random even easier (42%), which is why "joined window text" looked better than it
is.

## The limit of one correct caption

Only the judge's matched caption counts. Across all videos, "A car passed by." is answered correctly by
cars in many videos, but they score as misses. Measured (Gemini, no rerank): of 96 events missed across
videos, 48% are found when searching their own video, and in 65% the first result is from another video.
Short queries suffer most (≤ 6 words: 16% across videos; > 10 words: 53%). **Treat the all-videos
numbers as a lower bound** and the one-video numbers as the fairer guide.

"Right window" (time-only recall) isn't the fix: within one video a random ranking already gets 55%. The
fix is a relevance judgement of each returned caption, deferred to Stage 6's question set.

## Paired bootstrap by video

Events in one video aren't independent (same camera, same captioner quirks). To compare two settings, we
resample **videos** with replacement 2,000 times, score both settings on the same draw, and take the 2.5th
and 97.5th percentiles of the difference. If the interval includes 0, it's a tie.

Example: gated − ungated, Gemini end-to-end r@5 = −1.7 points [−3.8, 0.0], a tie.

## Dev numbers (gated, default search)

| Captions | Caption recall | Search r@5 one video / all | End-to-end r@5 one video / all |
|---|---|---|---|
| Gemini | 69.9% | 70.1% / 42.5% | 49.0% / 29.7% |
| Qwen x2-v2 | 53.6% | 62.5% / 32.0% | 33.5% / 17.2% |

## Interview questions

1. **Why report search recall on described events separately from end-to-end recall?**
   To tell whether a miss is the captioner's or the search's. Here, across videos, search loses more
   than captioning, so the next work belongs in text and context, not in the captioner.
2. **What does a random baseline add to a recall number?**
   How hard the task is. 70% within one video is good against a 25% baseline; the same 70% against a 60%
   baseline would mean little.
3. **Why bootstrap over videos rather than over events?**
   Events in one video are correlated. Resampling events treats them as independent and gives intervals
   that are too narrow.
