# Coverage, caption recall, share of dense, lost and gained events

These metrics answer different questions in a chain:

1. **Coverage:** did the gate keep the footage where the event happens? (No captions or judge involved.)
2. **Caption recall:** do the captions of the kept windows describe the event? (The judge decides.)
3. **Share of dense:** how much of the ungated caption recall does a gate keep?
4. **Lost / gained events:** which events changed between ungated and gated, and why?
5. **Anomaly-event recall:** did the captioner *flag* the anomaly-labelled events as anomalous?

- Code: `src/anveshan/eval/gate_metrics.py` (coverage), `src/anveshan/eval/caption_metrics.py` (Stage 3b recall),
  `src/anveshan/eval/gate_impact.py` (gated recall, lost/gained)
- Dev numbers below: 32 videos, 239 UCA events, 675 windows on the 8/6 grid (8 s windows, 6 s stride).

## Shared building blocks

**Event:** one UCA annotation, a sentence with a time span. Example: *"The man in blue clothes shoots at
the man in gray clothes"*, 20.0–23.5 s.

**Window overlap rule:** a window "overlaps" an event if they share at least **min(1 s, event duration)**
(`eval.caption_metrics.min_overlap_s: 1.0`). A 0.5 s event needs 0.5 s of overlap; a 10 s event needs 1 s.
This rule decides which windows' captions the judge sees.

**Dense:** the reference case with no gate (`none`): every window is captioned.

---

## 1. Coverage

```
covered seconds = length of (event span ∩ union of kept windows)
coverage        = covered seconds / event duration          # 0..1
coverage@0.5    = share of events with coverage ≥ 0.5
coverage_any    = share of events with coverage > 0
lost_rate       = share of events with coverage = 0
```

Overlapping kept windows are merged first, so a second seen by two windows counts once.

**Example.** Event 20–30 s (10 s). Windows on the 8/6 grid: [18, 26], [24, 32], [30, 38].

- Gate keeps [18, 26] only: covered = 20–26 = 6 s, coverage = **0.6**. Counts for coverage@0.5.
- Gate keeps [30, 38] only: covered = 30–30 = 0 s, coverage = **0**. Lost before captioning even starts.
- Gate keeps [18, 26] and [24, 32]: union [18, 32], covered = 10 s, coverage = **1.0**.

**What it's for:** it's cheap (no model calls), so Stage 1b and 1c sweep dozens of gates on it. It is
only a proxy: a window can cover an event and its captions still miss it.

Chosen gate `trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1`: coverage@0.5 **0.937**, coverage_any **0.987**.
`default` (motion): 0.874 / 0.937.

---

## 2. Caption recall

For each (event, captioning model, gate), the event gets one **status**:

| Status | Meaning | In the denominator? | Counts as described? |
|---|---|---|---|
| `no_window` | no window overlaps the event even with no gate (grid ceiling) | no | — |
| `gated_out` | windows overlap, but the gate kept none | **yes** | no |
| `no_captions` | kept windows all failed or have zero caption events | yes | no |
| `judge` | the judge saw the kept windows' captions | yes | if the judge says yes |

```
caption recall = described events / events in the denominator
```

A gated-out event stays in the denominator on purpose: losing it is exactly the gate's cost.

**Example (Gemini, dev):**

| | Events | gated_out | no_captions | judged | judge yes | Recall |
|---|---|---|---|---|---|---|
| dense (`none`) | 239 | 0 | 3 | 236 | 172 | 172 / 239 = **0.720** |
| chosen track gate | 239 | 4 | 2 | 233 | 167 | 167 / 239 = **0.699** |
| `default` (motion) | 239 | 17 | 4 | 218 | 161 | 161 / 239 = **0.674** |

Qwen dense is 0.439 (105 / 239).

**What the judge sees:** the UCA sentence, its time span, and the caption events of every kept window
that overlaps the event, in time order. See [judge-and-bootstrap.md](judge-and-bootstrap.md) for the
rules it applies.

**Caching:** the judge's cache key is the *content* it sees, not the event ID. If a gate keeps every
window overlapping an event, the input is byte-identical to the dense one, so it's a cache hit at no
cost. Only events whose window set changed are billed. (Stage 1c: 260 new calls, $0.70.)

**Pooled, not averaged per video:** recall is a ratio of sums over all events (172 / 239), not an
average of per-video recalls. A video with 20 events weighs 20×, a video with one event 1×.

---

## 3. Share of dense

```
share of dense = gated caption recall / dense caption recall      # same captioning model
```

Chosen gate, Gemini: 0.699 / 0.720 = **0.970** ("keeps 97% of dense recall"). Qwen: 0.427 / 0.439 =
0.972.

**Why use it:** Gemini and Qwen have very different absolute recall (0.72 vs 0.44). The share puts a
gate's cost on one scale for both captioning models.

---

## 4. Lost and gained events

- **Lost:** described dense, not described under the gate. Split by reason:
  - `lost_gated_out`: the gate kept no overlapping window;
  - `lost_no_captions`: the kept windows had no caption events;
  - `lost_judge_no`: the judge saw fewer captions and said no. The missing window held the key caption.
- **Gained:** *not* described dense, but described under the gate.

Gains happen because the judge isn't monotonic. With fewer captions, it sometimes says yes where it
said no on the full set (in Stage 3c's dry run, Vandalism038 #3 flipped to described when windows were
removed). Gains are reported next to losses so that net recall doesn't hide churn.

Chosen gate, Gemini: lost **5** (2 gated out, 3 judge no), gained 0, so 172 − 5 + 0 = 167.

Files: `lost_events_{gemini,qwen}.csv`, `gained_events_*.csv` in the metrics run.

### "Why dropped" (Stage 1c failure analysis)

For each event lost by a track gate, each dropped overlapping window is classified, and the most specific
reason wins:

- **below thresholds:** a tracked object with ≥ 10 boxes was there, but too still;
- **tracked too briefly:** tracked, but fewer than 10 strong boxes and no counted entry/exit;
- **detected, never tracked:** boxes of the classes, but without a track ID;
- **nothing detected.**

---

## 5. Anomaly-labelled events and anomaly-event recall

41 of the 239 dev events are labelled **anomaly** (the crime itself, e.g. the shot, the punch); the other
198 are **normal** (arrivals, walking, aftermath). Labels: `eval/uca_dev_anomaly_labels_v3.json`.

Two different numbers use these labels:

- **Anomaly-labelled events lost:** caption-recall losses (above) restricted to the 41. This is
  "anomaly-labelled lost (G / Q)" in the gate tables. Chosen gate: 1 / 0.
- **Anomaly-event recall:** the share of the 41 where some kept overlapping window has a caption event
  that the **captioner itself flagged** `anomaly: true`. There is no judge. It measures whether the
  captioner raises a flag, not whether it describes the event well.

```
anomaly-event recall = anomaly-labelled events with ≥ 1 flagged caption in a kept overlapping window / 41
```

Gemini dense: 30 / 41 = **0.732**; chosen gate 29 / 41 = **0.707**.

---

## Watch out

- **Judge noise:** the judge agrees with human labels 72.5% of the time. A difference of 1–2 events
  between gates is within that noise.
- **UCA quiet windows contain unannotated activity** (people walking that no sentence mentions), so
  "quiet" on dev is busier than quiet on real footage.
- **Coverage ≠ recall:** the chosen gate's coverage@0.5 is 0.937, but its share of dense is 0.970,
  because a partly covered event can still be described.

## Sources

- Stage 3b dense metrics: `runs/captions/metrics/metrics/20261214-161859_93b87a1/summary.md`
- Stage 1c gated metrics: `runs/gate/impact/track/metrics/20261215-130058_55d751a/`
  (`outcome_counts.csv`, `headline.csv`, `coverage_vs_caption_recall.csv`)
