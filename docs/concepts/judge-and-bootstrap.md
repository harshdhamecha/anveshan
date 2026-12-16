# The caption judge, agreement, and the paired bootstrap

Caption recall needs someone to decide, for each event: "do these captions describe it?" An LLM judge
does that. Its numbers then need error bars, which come from the paired bootstrap.

- Judge code: `src/anveshan/eval/judge.py`; prompt `docs/prompts/judge_v3.md`; decision `docs/decisions/0008-caption-judge.md`
- Bootstrap code: `src/anveshan/eval/caption_stats.py::paired_bootstrap`

---

## Part 1: the judge

**Model:** `claude-sonnet-5-5` (`judge.selected`), prompt v3 (`judge.prompt_version: 3`), effort medium,
thinking off, structured JSON output. It's from neither Google nor Qwen, the families being judged.

### What it sees (invented example)

```
REFERENCE (00:20.0–00:23.5): The man in blue clothes shoots at the man in gray clothes.

CAPTIONS:
Window 00:18–00:26 — scene: a petrol station forecourt at night
1. [window 00:18–00:26, early] a man in a blue jacket — walks toward a parked car — car — forecourt
2. [window 00:18–00:26, middle] a man in a blue jacket — fires a handgun at another man — handgun — next to the car
```

These are the caption events of every kept window overlapping the event, numbered in time order. The
judge is never told which captioning model wrote them.

### The question and the rule

"Would someone searching for the reference event be led to this moment by these captions?" In the
example above it answers **described**, matching caption 2. The verb differs ("fires a handgun at" vs
"shoots at") and the clothing colours are partly missing, but the main action is there.

Counts as described:

- a looser or closely related form of the main action ("threatens with a knife" for "stabs at");
- a visible effect that *stands for* the action ("smoke pours from the bonnet" for "the car catches fire");
- wrong or missing details (colours, counts, who does what) when the incident is there;
- the event split across several captions;
- simple movements (arrives, leaves) by a matching actor.

Does **not** count:

- only the setting, people or objects, with nothing like the action;
- a clearly different activity;
- **only the lead-up, the aftermath or "consistent with"** ("walks up to the window with a hammer" for
  "smashes the window"). This is v3's main change from v2.
- the action only in a scene line.

### Output

`described` (true/false), `matched_event`, strict detail flags `actor_ok` / `action_ok` / `object_ok`
(they can be false while `described` is true), and a reason of at most 25 words.

### Cache

The cache key hashes the judge model, prompt version and hash, request settings, and **what the judge
sees** (sentence, times, captions), not the event ID. Identical inputs are judged once and never
re-billed. That's why gate evaluations only pay for events whose kept windows changed.

### How good is it: agreement, kappa, self-consistency

Stage 3a hand-labelled 80 items (40 events × 2 captioning models) and compared the judge to those labels.

- **Agreement** = the share of items where judge and human give the same answer. Sonnet v3: **72.5%**
  vs labels_v1, 76.2% vs the blind re-labels, 82% on the 61 labels that survived re-labelling.
- **Cohen's kappa** = agreement corrected for chance:
  `κ = (observed agreement − agreement expected by chance) / (1 − chance agreement)`.
  If both said "yes" 60% of the time at random, they'd agree 0.6² + 0.4² = 52% by luck alone. κ = 0
  means no better than luck; 1 means perfect. Sonnet v3: **κ = 0.45** (moderate).
- **Lenient / strict:** of the disagreements, how many times the judge said yes where the human said
  no (9), and the reverse (13). This shows whether errors lean one way.
- **Self-consistency:** run the same items twice and count identical answers (98.8%). The API doesn't
  allow setting a temperature, so this is the measure of randomness.

The 85% target wasn't met. The gap is mostly label noise: several human labels contradicted both prompt
versions. The judge was accepted knowingly (decision 0008).

**Consequence:** treat a difference of 1–2 events between gates as noise.

---

## Part 2: the paired bootstrap

### The problem

Gated Gemini recall is 0.699 vs dense 0.720, a difference of −0.021. Is that a real loss, or could another
set of 32 videos easily show 0? We have only one dev set, so we can't simply measure again.

### The idea

**Resample the videos we have.** Draw 32 videos *with replacement* from the 32 dev videos (some appear
twice, some not at all), recompute the metric on that draw, and repeat 2000 times. The spread of the 2000
results shows how much the number depends on *which* videos happened to be in dev.

### Why resample videos, not events

Events in one video share a camera, lighting and captioning quality: if Qwen struggles with one dark
video, it misses all 12 of its events together. Resampling events would treat those as 12 independent
chances and make the error bars far too narrow. The video is the independent unit.

### Why "paired"

Each resample computes **both** sides of the comparison (e.g. gated and dense) on the **same** draw of
videos, then takes their difference. A hard video makes both lower, and that cancels in the difference.
Comparing two independently resampled numbers would leave the video difficulty in, and the bars would
be much wider.

### Steps

```
rng  = numpy default_rng(seed=42)
point = metric_A(all videos) − metric_B(all videos)
repeat 2000 times:
    sample = 32 video IDs drawn with replacement
    diff   = metric_A(sample) − metric_B(sample)      # ratio of sums over the sample's events
95% CI = 2.5th and 97.5th percentiles of the 2000 diffs
```

A video drawn twice counts twice (its events appear twice in the sums).

### Reading the results (`bootstrap.csv`)

| Comparison | Difference | 95% CI | Reading |
|---|---|---|---|
| chosen gate − dense, Gemini recall | −0.021 | [−0.041, −0.004] | a small loss, and the CI excludes 0, so it's likely real |
| chosen gate − dense, Qwen recall | −0.013 | [−0.029, 0.000] | touches 0: we can't tell it from no loss |
| Qwen − Gemini, dense recall | −0.280 | [−0.364, −0.198] | a large gap, clearly real |

Columns `a`, `b` are the two metric values, `diff` = a − b, and `ci_low` / `ci_high` are the bounds.
`valid_resamples` counts the draws where the metric was defined (2000 here).

### What the CI does not cover

- **Judge mistakes.** The bootstrap holds each judge answer fixed and only varies which videos are in. Judge
  noise (72.5% agreement) comes on top.
- **Different footage.** 32 short UCA clips can't stand for night, rain or hours of idle footage. The CI says
  "if the cameras were like these", nothing more.

Settings: `eval.caption_metrics.bootstrap_resamples` (2000), `eval.caption_metrics.seed` (42).
