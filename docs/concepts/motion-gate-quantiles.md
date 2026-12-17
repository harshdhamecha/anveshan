# Motion gates and quantile thresholds (and why they were dropped)

Stage 1b's motion gates keep a window if enough pixels change. Their thresholds were set as
**quantiles of the dev windows**. On 2026-12-15 pixel-motion gating was dropped from the product
direction. This file explains what those gates computed, what a "quantile threshold" is, and why it
doesn't transfer to other cameras.

- Code: `src/anveshan/ingest/motion.py` (per-frame signals), `src/anveshan/ingest/windows.py` (window stats),
  `src/anveshan/eval/gate_sweep.py::resolve_thresholds` (quantile → number)
- Gate IDs: `mot_dfp90_q50_hb1` = mode motion, signal **d**iff_**f**rac_**p90**, threshold = the **50th**
  percentile, heartbeat on. `md_…` = motion **and** detector.

## Step 1: a per-frame motion number (diff_frac)

At each sampled frame (5 fps):

1. Convert to grey and blur with a 5×5 Gaussian (`perception.motion.blur_ksize`), which suppresses
   compression noise.
2. Take `|this frame − previous frame|` per pixel (0–255).
3. A pixel "moved" if that difference is > **25** (`perception.motion.diff_pixel_threshold`).
4. **diff_frac** = moved pixels / pixels considered (the on-screen clock and manual masks are excluded).

Example at 320×240 = 76 800 px: a small distant person walking changes about 400 px, so diff_frac ≈ 0.005
(0.5%). A car crossing close to the camera might give 0.05.

(MOG2 background subtraction gives a similar per-frame `mog2_frac`, which uses a learned background
instead of the previous frame.)

## Step 2: one number per window (p90)

An 8 s window has about 40 diff_frac values. **diff_frac_p90** = their 90th percentile, i.e. "the motion
level reached in the busiest ~4 frames, ignoring the single most extreme". This percentile is *within
one window*, like the track gate's within-track p90. It is harmless.

## Step 3: the threshold, a quantile across the dataset (the problematic part)

A number was needed for "enough motion". Instead of picking one by hand, Stage 1b took the **q-th
percentile of diff_frac_p90 over all 675 dev windows**:

```
threshold(q) = percentile( [diff_frac_p90 of every dev window], q )
keep window   if its diff_frac_p90 > threshold(q)        (or it's a heartbeat window)
```

Resolved values on the 8/6 dev grid:

| Gate | q | Threshold (share of pixels) | ≈ pixels at 320×240 | Skip on dev |
|---|---|---|---|---|
| `mot_dfp90_q10_hb0` | 10 | 0.0 | 0 (any change at all) | 11% |
| `md_dfp90_q25_…` | 25 | 0.00164 | 126 | 22% (hb1) / 26% (hb0), with the detector |
| `mot_dfp90_q50_…` | 50 | 0.0110 | 844 | 40% (hb1) / 50% (hb0) |
| `mot_dfp90_q75_hb1` | 75 | 0.0459 | 3 523 | 59% |
| `default` | — (hand-set) | 0.005 | 384 | 32% |

### Example: what "q50" really means

Sort all 675 dev windows by diff_frac_p90. The window in the middle has 0.0110. `q50` means "keep the
busier half of **dev**". On dev, that's 844 changed pixels.

Now put the same gate on two other cameras (illustrative numbers):

- **Night camera with sensor noise.** Grain alone changes 2% of pixels every frame. Every window exceeds
  0.0110, so nothing is skipped. Cost goes up and the gate does nothing.
- **Clean 1080p camera, far shot.** A person walking covers 0.1% of the frame. They're below 0.0110 and
  skipped, so recall drops.

The threshold is **0.0110**, a fixed number that was *found* by ranking dev. It is not "the median of
this camera". On a new camera it means something different, and fixing it means measuring that camera's
own distribution, which is per-camera tuning.

**Why the number doesn't transfer:**

- **Pixel share depends on distance and resolution:** the same person is 400 px near and 20 px far.
- **Noise, rain, trees, headlights and lighting changes** add pixel change that isn't activity.
- **The 25-level pixel threshold** interacts with brightness and compression: at night, the noise
  crosses it far more often.
- **Dev's mix of busy and quiet** sets the ranking. Dev is 70% busy, so "the median dev window" is
  much busier than the median window on a real camera.

## Contrast with the track gate

| | Motion gate | Track gate |
|---|---|---|
| Unit | share of the frame's pixels | the object's own size |
| Where a percentile is taken | **across all dev windows** (sets the threshold) | **within one track in one window** (removes outlier boxes) |
| Same event on a near and a far camera | different numbers | same number |
| Sensor noise and rain | raise the signal | don't create person or car tracks |
| What it misses | nothing that moves pixels, but it keeps a lot of noise | in-place actions with tiny box change, tracker failures |

Both use "p90". What matters is **what the percentile runs over**: within one object or window, it only
ignores outliers; across the dataset, it turns dev's ranking into a fixed threshold.

## What the motion gates did well

Stage 3c motion gates lost **no** anomaly-labelled events up to 50% skip. Pixel change sees arms moving
even when a box barely changes. That is why the thin margin of the track gate's shape signal
([track-gate-signals.md](track-gate-signals.md)) is the thing to watch, and why "in-box motion" stays on
the list of later options if long real footage shows the margin breaking.

## Sources

- Thresholds: `eval.gate_impact.shortlist` in `configs/default.yaml` (resolved values stored next to each ID)
- Stage 1b sweep report and Stage 3c gate impact: `runs/gate/sweep/gate_v1/dev/…/summary.md`,
  `runs/gate/impact/motion/metrics/20261215-104730_55d751a/summary.md`
- Decision: `docs/prompts/stage1c-track-gate-prompt.md` (no pixel-motion gating, no dataset-quantile thresholds)
