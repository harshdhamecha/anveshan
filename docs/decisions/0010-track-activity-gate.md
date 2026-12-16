# 0010: Window gate: track-activity gate `trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1`

- **Date:** 2026-12-16
- **Status:** Accepted and applied (2026-12-16): `gate.mode: track` in `configs/default.yaml`.
  `caption --gate config` and `ingest.gate` compute the track signals in memory (`ingest.gate.gate_input`);
  on dev they keep the same 504 of 675 windows as the Stage 1c evaluation. The `motion` and `detector`
  sections stay: Stage 3b's quiet-window definition and the windows tables use them. The Stage 1b
  reproduction check now takes the reference run's own `gate:` block (232/232 still match).
- **Spec:** `docs/prompts/stage1c-track-gate-prompt.md`. Full results:
  `runs/gate_impact_track/20261215-130058_55d751a_metrics/summary.md`. Explainer:
  `docs/concepts/track-gate-signals.md`.

## Context

The gate decides which 8 s windows (6 s stride) are sent to the captioning model. Stage 1b/3c measured
pixel-motion gates whose thresholds are quantiles of the dev windows (`docs/concepts/motion-gate-quantiles.md`).
They kept recall well, but a quantile of dev is a fixed pixel-share number that means something different
on every camera (noise, night, resolution, distance), so it would need per-camera tuning. On 2026-12-15
pixel-motion gating was dropped from the product direction. Detector presence alone barely saves cost
(it keeps 92% of quiet windows: parked cars, standing people).

Stage 1c built a gate from tracks instead: per (window, track) signals measured in the object's own size,
with no threshold taken from a dataset quantile.

## Decision

Gate **`trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1`**. A window is kept if any person, vehicle or animal track in it
has:

- ≥ 10 boxes at confidence ≥ 0.3 in the window, and travel ≥ 0.25 or shape ≥ 0.3 (body sizes), or
- an entry or exit in the window, of a track lasting ≥ 1 s with mean confidence ≥ 0.3,

or if it is a heartbeat window (one every 30 s).

Settings when applied: `gate.mode: track`, `gate.track.{classes, min_conf: 0.3, min_obs: 10,
travel_min: 0.25, shape_min: 0.3, shape_min_size_px: 0, entry_min_track_s: 1.0}`, `gate.heartbeat: true`,
`gate.heartbeat_s: 30`. The full entry is in `eval.gate_impact_track.shortlist`.

## Results (dev, 32 videos, 239 events, judge Sonnet 5.5 v3, Gemini steady prices)

| Gate | Skip | Share of dense recall (Gemini / Qwen v1) | Anomaly-labelled lost (G / Q) | Quiet windows kept | $ per camera-day, 10%-busy camera (still – quiet like dev) |
|---|---|---|---|---|---|
| `none` | 0% | 100% / 100% | 0 / 0 | 100% | $43.98 |
| **chosen** | **25%** | **97% / 97%** | **1 / 0** | **50%** | **$11.93 – $23.98** |
| same, heartbeat off | 32% | 95% / 96% | 2 / 0 | 38% | $3.92 – $19.32 |
| `default` (motion) | 32% | 94% / 93% | 0 / 0 | 44% | $11.62 – $21.04 |

- Gated − dense caption recall: Gemini −0.021 [−0.041, −0.004], Qwen −0.013 [−0.029, 0.000] (paired
  bootstrap over videos, 2000 resamples).
- The one anomaly-labelled loss (Vandalism036 #7) is a tracker failure (detected but never tracked, or
  tracked too briefly), not a threshold miss.
- Every in-place anomaly event lost by the strict variants (shootings, fights, shelf pushing) is kept:
  5 of 7 cross travel 0.25 or shape 0.3, and 2 (Shooting039 #3, Vandalism036 #1) are kept only by
  entry/exit.
- Existing gates are unchanged: all 232 Stage 1b settings reproduce exactly.

## Alternatives considered

- **Strict track variants (travel 1.0, shape 0.5):** cheaper (48–61% skip) but lose 4–9 anomaly-labelled
  events, mostly in-place violence.
- **`e3` instead of `e1`:** fewer quiet windows (47% vs 50%) but 1 point less recall. Entry/exit carries
  two in-place events, so the shorter minimum was kept.
- **Heartbeat off:** about 3× cheaper on a still camera, but it drops the safety net for things the
  tracker doesn't see (it rescued Explosion015) and loses about 2 points of recall.
- **Extra signals for in-place actions** (pixel motion inside the box, pose keypoints, person
  interaction): not pursued now. In-box pixel motion brings back camera-dependent thresholds; pose is
  unreliable on dev's ~50 px people; person interaction is the first to try if needed, since it uses
  existing tracks only.

## Consequences

- **The margin is thin.** In-place events sit at travel 0.27–0.51 and shape 0.34–0.89, while still-object
  shape jitter reaches about 0.2–0.29 at the 90th percentile. Revisit if long real footage shows still
  objects crossing the thresholds or in-place events falling under them.
- **The thresholds depend on the window length (8 s), the sampling rate (5 fps), and the detector and
  tracker** (their box jitter). Changing any of these means re-checking the thresholds. They don't depend
  on frame resolution, except through pixels on the object (see the explainer).
- **Tracker failures stay out of scope:** fire and smoke, untracked detections and brief tracks are caught
  only by the heartbeat.
- **Cost on real cameras is unmeasured:** dev is 70% busy; the projections bracket a quiet camera
  between "truly still" and "quiet like dev". Long real footage, including night, is the open item.
- The Stage 1c gate-impact numbers use Qwen's Stage 2 v1 captions; the gate choice doesn't depend on the
  Qwen setup (0009).
