# Anveshan — Gate evaluation (gate recall, skip rate, debugging outputs)

## Context and how to work

Anveshan answers investigation questions over CCTV footage. **Stage 1 (perception and window selection) is already built** in `src/anveshan/ingest/`: it wrote per-frame signals (`frames.parquet`, `detections.parquet`, `tracks.parquet`, `meta.json`) and window tables (`windows_W{W}_S{S}.parquet`) under `data/perception/<video_id>/`, and it has a pure function `select_windows(windows_df, gate_config)` that adds `keep` and `keep_reason` columns.

This task measures **how good each gate setting is**, using only those outputs plus the UCA ground-truth annotations. A gate decides which time windows get sent to a vision model later. A good gate drops many windows (saves compute) while dropping almost none of the real events.

Ground rules:

1. **Start in plan mode.** Read `CLAUDE.md`, the Stage 1 code (especially `select_windows`, the window columns, the gate config, and how outputs are stored per detector model), `configs/default.yaml`, the settings code, `eval/videos_v1.json`, the UCA file, and one video's Stage 1 outputs. Present a plan (files, functions, outputs, config keys, any mismatch with this prompt) and **wait for my approval before writing code.**
2. **Don't make assumptions; ask.** If the UCA file format, Stage 1 columns, output layout or anything else doesn't match what's described here, stop and ask. Batch your questions.
3. **Explain as you go.** I want to understand every metric. Comment the *why* in code, and explain non-obvious choices in a sentence or two.
4. **Stay in scope.** No vision-model calls, no captioning, no SQLite/FAISS, no retrieval metrics. **Don't choose a gate for me**: this tool reports, I decide.
5. **Don't change Stage 1 code.** If you find a bug there, report it with evidence and ask before touching it.
6. **Use the existing app uv environment** at the repo root. Never touch `serving/` or `~/serving/.venv`. Ask before adding dependencies (I expect `matplotlib`; anything else, justify).
7. **Don't commit without asking.** Suggest a commit message at the end.

## Variants to compare

Two window grids × two detector models = **4 variants**:

| Grid | Window length W | Overlap | Stride S |
|---|---|---|---|
| 8/2 | 8 s | 2 s | 6 s |
| 4/1 | 4 s | 1 s | 3 s |

Detector models: **YOLO11m** and **YOLO11l**.

- The grid changes which windows exist. The detector model changes only the detection signals; motion signals are the same for both, so motion-only settings should give identical results across detector models (check this, and tell me if they differ).
- **Before anything else, check how Stage 1 stores outputs for two detector models.** If running Stage 1 with YOLO11l would overwrite the YOLO11m outputs in the same folder, stop and tell me. Don't change Stage 1 to fix it without my approval. Tell me exactly which commands I need to run to get Stage 1 outputs for both models and both grids.
- If a window table for a grid is missing, build it with Stage 1's own window function (a fast derived step) and log that you did.
- Read each video's `meta.json` Stage 1 config hash. **Within one detector model, all dev videos must share the same hash; if not, stop and tell me.**

## Inputs

- **UCA annotations:** `data/annotations/uca/dev_v1.json` (put the path in config). Expected format: a JSON object keyed by video name; each value has `duration`, `timestamps` (list of `[start, end]` in seconds) and `sentences` (list of strings), paired by position (`timestamps[i]` goes with `sentences[i]`). **Verify this on the real file and show me one entry before relying on it.**
- **Video list and split:** `eval/videos_v1.json`. Run on **dev only by default**. Refuse `--split test` unless `--allow-test` is passed, and print a warning when it is (test results must not influence the gate choice).

## Data checks (run first, report counts)

On the dev UCA events, check and log:

- dev videos with no entry in the UCA file, and UCA entries with no matching dev video (list them; don't silently drop anything)
- events with `end <= start` → excluded, counted
- events with `start < 0` or `end > video duration` → clipped to the video, counted
- exact duplicate (video, start, end, sentence) rows → counted (keep them; they're separate UCA entries)
- videos where UCA's `duration` differs from Stage 1's decoded duration by more than 1 s → listed (timestamps may not line up)
- total events, events per video, and the event-duration distribution (min, median, p90, max, and counts under 2 s, 2–8 s, over 8 s)

Write these to `data_checks.json` and print a short summary.

## Metric definitions (implement exactly; unit-test each)

An **event** `e` is one UCA (timestamp, sentence) pair: `video_id, event_idx, start, end, sentence, category`, with duration `d = end − start`. Category comes from `videos_v1.json` (normal videos are category `Normal` and are included).

For a gate setting `g` on a variant, `K_g` = windows where `keep == True` after `select_windows`.

1. **Covered seconds:** merge the time intervals of the kept windows into a union (overlapping windows must not be double-counted), then intersect with `[start, end]`. `covered_s(e)` = total length of that intersection.
2. **Coverage:** `coverage(e) = covered_s(e) / d`, between 0 and 1.
3. **Gate recall at τ:** share of events with `coverage ≥ τ`. Report **τ = 0.5 (main metric)**, plus `recall_any` (coverage > 0) and `recall_full` (coverage = 1, within a 0.05 s tolerance for float error).
4. **Lost rate:** share of events with `coverage = 0`. These events can never be found later by any caption.
5. **Skip rate:** `1 − kept windows / total windows`, pooled over all dev windows of the variant (not averaged per video). Per-video values go in the per-video table.
6. **Grid ceiling:** the same recall computed with gate mode `none`. It should be close to 1; anything below 1 is caused by the grid itself (e.g. a dropped short final window), not the gate. Report it per grid so grid losses and gate losses are never confused.
7. **Aggregation:** report recall both **pooled over events** (micro) and **macro-averaged over categories** (average of per-category recalls, so a category with many events doesn't dominate).
8. **Best setting at a target recall:** for each variant and each target `T ∈ {0.95, 0.98, 0.99}` (recall@0.5), the setting with the **highest skip rate among those reaching at least T**; ties broken by higher recall, then by simpler mode (`none` < `motion` < `detector` < `motion_and_detector`). If no setting reaches T, say so. These answer my real question: "how much compute can I save without losing more than X% of events?"

Note: windows in the two grids differ in length, so skip rate is a fair cost comparison **within** a grid only. For comparing grids, also report **kept seconds of video** (sum of kept window lengths, counting overlap) per variant, since that's closer to what the vision model will process.

**Do not** compute a "gate precision" (share of kept windows overlapping a UCA event). UCA doesn't annotate every event, so a kept window with no annotation isn't necessarily wasted; that metric would mislead.

## Sweep

Read the settings from `configs/sweeps/gate_v1.yaml` (propose its exact contents in your plan). Apply the same settings to every variant. It should cover:

- `none` (reference)
- `motion` with a few motion signals (e.g. `diff_frac_p90`, `mog2_frac_p90`, and one more you justify) and thresholds. **Pick thresholds from the data**: the 10th, 25th, 50th, 75th and 90th percentiles of each signal across all dev windows of the grid, rather than guessed absolute values; explain why in the plan.
- `detector` with `min_conf ∈ {0.3, 0.4, 0.5}`, `min_frames ∈ {1, 2, 3}`, and two class sets: people and vehicles (person, bicycle, car, motorcycle, bus, truck), and the same plus common animals (dog, cat, cow, horse).
- `motion_and_detector` for a small subset of the above (don't take the full cross-product; propose one).
- Every mode with heartbeat on and off.

Keep it to **about 60 settings per variant**: prefer a few well-spread values over a fine grid. I can widen the sweep later around whatever looks promising. Give each setting a short readable ID (e.g. `det_c0.4_f2_pv_hb1`) plus a hash of its full parameters, and mark the setting matching the current `gate:` defaults in `configs/default.yaml` as `default`.

**Debug settings** (which get per-event tables and timelines): the `default` setting and the best-at-target settings from metric 8, per variant, plus any passed via `--debug-setting`.

## Outputs

Everything goes in `runs/gate_eval/<run_id>/` (run_id = timestamp + short git hash), with a `manifest.json`: git commit, full config, variants, sweep file hash, hashes of the UCA file and `videos_v1.json`, Stage 1 config hash per detector model, package versions, and runtime.

### CSV files (every row carries `grid` and `detector_model` columns)

- `settings.csv` — one row per variant × setting: ID, all parameters, recall@0.5, recall_any, recall_full, lost rate, macro recall, skip rate, kept and total windows, kept seconds, `is_default`, and which targets (if any) it is the best setting for. Sorted by variant, then recall@0.5 descending.
- `best_at_target.csv` — one row per variant × target: the chosen setting and its numbers. **This is the table I'll decide from**, so keep it small and readable.
- `per_category.csv` — variant × setting × category: events, recall@0.5, lost rate, skip rate.
- `per_duration.csv` — variant × setting × duration bucket (<2 s, 2–8 s, >8 s): events, recall@0.5, lost rate.
- `per_video.csv` — variant × setting × video: category, total windows, kept windows, skip rate, events, covered, lost.
- `per_event.csv` — **debug settings only**. Columns: variant, setting, video, category, event_idx, start, end, duration, sentence, coverage, covered, lost, IDs of the kept windows overlapping it, their `keep_reason`s, and **the signals of the best-overlapping window (kept or not)**: its motion statistics, per-class max counts, and whether it was a heartbeat window. This table answers "why was this event dropped?".
- `lost_events.csv` — the `per_event` rows with `lost == True`, sorted by variant, category, video.

### Images (matplotlib, PNG: titles, axis labels with units, legends)

1. `tradeoff_<grid>_<model>.png` — one per variant: recall@0.5 (y) against skip rate (x), one colour per gate mode, marker shape for heartbeat on/off, the default setting and best-at-target settings highlighted and labelled, horizontal dashed lines at the grid ceiling and at each target. **These are the main charts.**
2. `per_category.png` — recall@0.5 per category for the best setting at T = 0.98 in each variant, as grouped bars (one group per category, one bar per variant).
3. **Per-video timelines** (`timelines/<grid>_<model>/<setting>/<video_id>.png`) for the debug settings. One figure per video, time on the x-axis, stacked panels:
   - the motion signal used by the setting, with its threshold as a horizontal line (for detector-only settings, show `diff_frac` for context);
   - detector counts over time for the gate's classes (one line per class), with the `min_conf` used noted in the title;
   - windows as horizontal bars: kept windows coloured by `keep_reason`, dropped windows in light grey, heartbeat windows marked;
   - UCA events as bars coloured **green (covered), orange (partially covered, 0 < coverage < 0.5), red (lost)**, labelled with their event index (sentence text in a side legend, truncated to fit).
   These are the main debugging tool: together with the signal columns in `per_event.csv`, they should explain every lost event without opening the video.

Also write a short `summary.md` in the run folder: run info, data-check counts, a one-line plain-language definition of each metric, the grid ceilings, the `best_at_target` table, the default setting's numbers per variant, and the 3 worst categories per variant. Keep it under one screen.

## Logging

Log to console and to `runs/gate_eval/<run_id>/gate_eval.log`: data-check counts, each step's timing, warnings for anything excluded or clipped, and at the end the same headline numbers as `summary.md`.

## Command line

Propose the final name; something like:

```bash
uv run python -m anveshan.eval.gate_eval \
  --split dev --grids 8/6 4/3 --detectors yolo11m yolo11l \
  --sweep configs/sweeps/gate_v1.yaml \
  [--debug-setting <setting_id> ...] [--videos <id> ...] [--no-images]
```

`--videos` restricts to a few videos for quick debugging. `--no-images` skips plotting for fast reruns.

## Code layout

Put it in `src/anveshan/eval/` (e.g. `gate_eval.py` for metrics and the CLI, `gate_plots.py` for charts). Keep metric functions pure and separate from file I/O and plotting so they're easy to test. Reuse Stage 1's `select_windows`; never reimplement gate logic.

## Tests (pytest)

- **Interval union and coverage** on hand-worked cases: event inside one kept window; event spanning two overlapping kept windows (no double counting); event spanning a kept and a dropped window (partial); event in a gap between kept windows; event extending past the video end (clipped); no kept windows (all lost).
- **Recall thresholds** at the τ = 0.5 boundary (exactly 0.5 counts as covered), `recall_any`, `recall_full` with the float tolerance.
- **Skip rate** pooled vs per-video, and **kept seconds** with overlapping windows.
- **Best at target** on a small hand-made table: picks highest skip rate meeting the target, tie-breaks correctly, reports when no setting qualifies.
- **Grid ceiling:** mode `none` gives recall 1.0 on a synthetic video whose grid covers every event.

## Report back to me

1. How Stage 1 stores outputs per detector model, and the exact commands I need to run (if any) before this evaluation can run on all 4 variants.
2. The UCA format you found (one example entry) and the data checks.
3. The sweep file you used and the number of settings.
4. Grid ceilings per grid, and the `best_at_target` table.
5. Whether motion-only results matched across detector models.
6. The worst categories and the lost-event patterns you see in the timelines and `lost_events.csv` (e.g. "fires with no people", "events in the first 2 s during MOG2 warm-up", "timestamp overlay").
7. Anything that looks wrong or surprising, including possible Stage 1 issues.
8. The path to `summary.md`, and a suggested commit message.
