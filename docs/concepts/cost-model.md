# Cost model: $ per camera-day, busy and quiet windows, scenarios A and B

How much does it cost to caption one camera for one day, and how does a gate change that?

- Code: `src/anveshan/eval/gate_impact.py` (`gemini_cost`, `busy_windows`, `still_keep_rate`, `project_per_day`)
- Prices: Gemini 3.8 Flash steady **$1.50 / $7.50 per million tokens** (input / output), from
  `eval.caption_metrics.gemini_prices`. (An intro price of half that runs until 2026-12-31; reports
  footnote it.)

## 1. Measured cost on dev

```
cost of a window = input tokens × input price + (output + thinking tokens) × output price
$ per camera-day = (cost of the windows the gate keeps / all footage hours) × 24
```

Every captioned window has its real token counts from Stage 2, so this uses no estimates.

**Divide by all footage hours, not kept hours.** A skipped window's footage was still recorded. A gate
that skips half the windows halves the cost per camera-day.

Dev: 675 windows, 1.117 footage hours.

| Gate | Skip | Gemini $ per camera-day (dev) |
|---|---|---|
| `none` (dense) | 0% | $46.64 |
| chosen `trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1` | 25% | $35.53 |
| `default` (motion) | 32% | $32.45 |

Qwen runs on our own GPU, so its cost is **GPU-hours per camera-day** (≈ 0.23 GPU-seconds per window
with the Stage 2 setup) instead of dollars.

## 2. Why the dev number misleads: busy vs quiet

UCA clips are cut around incidents, so dev is unusually busy. A real camera is mostly quiet.

- **Busy window:** overlaps some UCA event by ≥ min(1 s, event duration). The busy/quiet split comes
  from the labels, not from any gate's signal, so it can't favour one gate.
- **Quiet window:** all the others.

Dev: **475 busy, 200 quiet**, so it is 70% busy. A real camera might be 5–10% busy.

Cost per window is about the same either way: dense Gemini **$0.0033** per busy window and **$0.0030** per
quiet window. What a gate changes is **how many** of each it keeps.

## 3. The projection formula

```
$ per day = windows per day × ( busy share × keep_busy × cost per busy window
                              + (1 − busy share) × keep_quiet × cost per quiet window )
```

- windows per day = 24 × 3600 / stride = 86 400 / 6 = **14 400**
- busy share: an assumption about the camera (5%, 10%, 25%, 50% in the reports)
- keep_busy: the share of dev's busy windows the gate keeps
- keep_quiet: the share of quiet windows the gate keeps, which depends on the scenario below

## 4. Scenarios A and B: what "quiet" looks like

We don't have long real footage, so the quiet keep rate is bracketed:

- **Scenario A, "quiet like dev's":** keep_quiet = the gate's keep rate on dev's 200 quiet windows.
  These still contain people walking and cars passing that no sentence describes, so A is the
  pessimistic end.
- **Scenario B, "truly still":** nothing moves and nothing is detected. Motion and track gates keep only
  their heartbeat windows: stride / heartbeat_s = 6 / 30 = **20%** with the heartbeat on, **0%** with
  it off. Detector-presence gates have no B: a parked car keeps every window.

A real camera lies between A and B.

**Example: the chosen gate on a 10%-busy camera.** It keeps about 85% of busy and 50% of quiet windows on
dev.

- B: 14 400 × (0.1 × 0.85 × $0.0033 + 0.9 × **0.20** × $0.0030) ≈ **$11.9** per day
- A: 14 400 × (0.1 × 0.85 × $0.0033 + 0.9 × **0.50** × $0.0030) ≈ **$24** per day

The report gives $11.93 – $23.98 (it uses each gate's exact cost per kept window).

| Gate (10% busy) | B (still) | A (quiet like dev) |
|---|---|---|
| `none` | $43.98 | $43.98 |
| chosen, heartbeat on | $11.93 | $23.98 |
| same gate, heartbeat off | $3.92 | $19.32 |
| `default` (motion) | $11.62 | $21.04 |

## What this tells you

- **On quiet cameras, the quiet keep rate drives cost.** Recall is measured on busy windows; cost is
  spent on quiet ones.
- **The heartbeat sets a floor.** With it on, at least 20% of still footage is captioned: 14 400 × 0.2 ×
  $0.0030 ≈ $8.70 per day on a fully still camera. (The reports' "heartbeat floor" is $9.84, because on
  dev 145 of 675 windows, 21.5%, are heartbeat windows, priced at dev's busier mix.) Turning it off cuts the still-camera cost about 3×, but drops the safety net (see
  [track-gate-signals.md](track-gate-signals.md)).
- **Recall doesn't depend on the busy share**, because it's measured per event; cost does.

## Watch out

- Scenario A uses dev's quiet windows, which are short gaps around incidents, not hours of real
  idle footage. Long real footage, including night, is the open item.
- The cost per window assumes the Stage 2 caption prompt and output length; a different prompt changes it.

## Sources

`runs/gate_impact_track/20261215-130058_55d751a_metrics/cost_sensitivity.csv` and the `cost_sensitivity`
block of `metrics.json` there (windows per day, busy/quiet counts, $ per window).
