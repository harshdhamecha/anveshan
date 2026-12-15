# Stage 1c — Track-based activity gate (detector + tracker + heartbeat, no pixel motion)

## 0. How to work (read first)

- **Start in plan mode.** Read the repo (especially Stage 1 `ingest/windows.py`, `ingest/gate.py`, `perceive.py`; Stage 1b `gate_eval` / `gate_sweep` / `gate_metrics`; Stage 3c `gate_impact`), then present a plan and **wait for my approval** before writing code.
- **Don't assume. Ask.** If a file, column, setting or config value isn't where this prompt says, or the prompt is ambiguous, stop and ask. Don't invent a substitute. The signal definitions in section 3 are proposals: confirm or challenge them in the plan, with numbers from our data.
- **Explain as you go.** I'm learning while building. When you make a design choice (signal, statistic, rule), say in 2–3 sentences what it is and why, with a concrete example from our data.
- **Strict scope.** This stage only. **No new captioning** (no vLLM, no Gemini calls), no Qwen tuning, no indexing, retrieval, agent or MCP work, no test split, no downloads (long real footage is a later step: write it under "Notes for later"). **Don't choose the gate for me**: report the trade-offs; I decide. Don't edit the `gate:` block of `configs/default.yaml`.
- **Existing gates must not change.** You may add a new mode to `select_windows`, but every existing mode must give exactly the same keep decisions as before: re-run Stage 1b's 58 settings (8/6 and 4/3, both detectors) and show that every `param_hash` and kept-window count in the Stage 1b `settings.csv` is reproduced.
- **Environment.** Use the app uv env at the repo root. **Never touch `serving/` or `~/serving/.venv`.**
- **Secrets** come from `.env` (Anthropic API key, for the judge only). Never print them or write them into logs or manifests.
- **Never commit without asking me.**
- **Don't over-engineer.** polars, numpy, matplotlib and small functions. Reuse Stage 1b (sweep expansion, coverage scoring, Pareto, plots) and Stage 3c (gated judge items, judge cache, cost, bootstrap, cost sensitivity) instead of copying.

## 1. Goal and why

Stage 3c showed that pixel-motion thresholds (`diff_frac_p90 > t`) are a property of the camera, not of the scene: `t` is a dev quantile, and noise, night, rain or resolution change what it does, so every camera would need tuning. Detector **presence** + heartbeat behaves the same everywhere, but it keeps every window with a parked car or a standing person in view (on dev it skips only 6% of windows and keeps 92% of quiet windows), so it barely saves cost.

This stage builds and evaluates a gate that keeps a window when a tracked person or vehicle is **active**, measured relative to the object's own size, plus the heartbeat. No pixel-motion thresholds. The questions:

> 1. How much does a track-activity gate skip, and how much coverage and caption recall does it keep, compared with detector presence and with the Stage 1b motion gates?
> 2. Does it stop paying for static objects (parked cars, standing people)?
> 3. Which events does it lose, and why (object not detected, detected but not active enough, tracker failure)?

## 2. What we already know (verify before relying on it)

- ByteTrack runs on every **sampled** frame (`perception.sample_fps` = 5), not on every source frame: an 8 s window has up to 40 boxes per track. Per-frame boxes with `track_id` are in `data/perception/<model>/<video>/detections.parquet` (`t, track_id, class_name, conf, x1, y1, x2, y2`); `tracks.parquet` is only a per-track summary. The windows table has `track_ids`, `n_tracks` and `class_stats`, but no per-track movement.
- A quick measurement (max displacement of the box centre within an 8 s window, divided by the median box width; yolo11m, 8/6):

  | Object | Value |
  |---|---|
  | Parked car, Burglary079 track 1 (24 px wide, present all 495 s) | 0.06–0.11 |
  | Standing person, Burglary079 | 0.07 |
  | Car driving, Burglary079 track 21 | 1.7 |
  | Walking people, Burglary079 | 3–6 |
  | Fighting039 127.8–146 s (beating, falling) | 0.48, 0.52; one fighter's box height changed by 0.77 of its median |
  | Shoplifting036 98.7–116 s (putting a dress away) | 0.18–0.89 |

  So box jitter is about 0.1 widths for people and vehicles alike, travel is clearly above 1, and in-place actions (fighting, reaching, falling) sit around 0.2–0.5 in displacement but change the box's shape. Reproduce these numbers with your implementation as a sanity check (section 5, Part A).

## 3. Signals (proposal: confirm or challenge in the plan)

**No threshold may be derived from dataset quantiles** (no "q50 of dev windows"): every threshold is a fixed, object-relative number (e.g. 0.5 body widths) that means the same on any camera. The only percentiles below are taken **within one track in one window**, over that object's own boxes, to ignore a few outlier boxes (a tracker glitch, a bad detection); they never look at other windows or videos.

Per (window, track), using the track's boxes inside the window, only for tracks of the gate's classes with conf ≥ `min_conf`, and only if the track has at least `min_obs` boxes in the window:

- **size** = sqrt(median width × median height) of the track's boxes in the window (comparable for tall people and wide cars).
- **travel** = how far the object's centre gets from its usual position in the window, ignoring the most extreme 10% of its own boxes: the 90th percentile, over this track's boxes in this window, of |centre(t) − median centre| / size. Example: a standing person with 36 boxes at 0–0.1 widths, 3 at 0.2–0.3 and one tracker glitch at 2.5 gets ~0.1 (the max would give 2.5). Measured from the median position, not first-vs-last, so out-and-back movement (reaching into a shelf and back) still counts.
- **shape** = how much the box's width or height varies in the window, ignoring the most extreme 10% of its own boxes at each end: max over {width, height} of (p90 − p10) / median, all over this track's boxes in this window. Catches falling, bending, reaching.
- **entry / exit** = the track starts (first box) or ends (last box) inside the window, not at the video's start or end, and the whole track lasts at least `min_track_s`. Short tracks (ID switches, flicker) don't count.

A window is **active** if any qualifying track has travel ≥ `travel_min`, or shape ≥ `shape_min`, or (when enabled) an entry or exit. The gate keeps active windows, plus heartbeat windows when the heartbeat is on.

Questions to settle in the plan, with data: is sqrt(w × h) better than width; does `shape` fire on box jitter of small boxes (a 24 × 13 px car changes by a pixel or two per frame); how the within-track p90 (decided: keep it) behaves for tracks with only a few boxes in a window; how should a window with a track present in only a few frames be handled; where do these features live (a separate per-video table is preferred: don't change the existing `windows_*.parquet` files, or Stage 1b's stale-table check would fire).

## 4. Inputs (confirm each exists before planning; ask if not)

- Stage 1: `data/perception/yolo11m/<video>/{detections,tracks,meta}.parquet/json` and `windows_W8_S6.parquet` (also yolo11l and 4/3 for the reproduction check only).
- Stage 1b: `configs/sweeps/gate_v1.yaml`, `src/anveshan/eval/gate_eval.py`, `gate_sweep.py`, `gate_metrics.py`, the latest `runs/gate_eval/*/settings.csv`.
- Stage 3c: `src/anveshan/eval/gate_impact.py`, `eval.gate_impact` config, the latest `runs/gate_impact/*_judge` and `*_metrics` runs (dense reference, busy/quiet split, cost sensitivity).
- Stage 3b captions `data/captions/<tag>/W8_S6/` and judge (pinned `judge.selected`, `judge.prompt_version`, cache under `data/judge/cache/`).

## 5. Work

### Part A — Signals and sanity checks

1. Compute travel, shape and entry/exit per (window, track) for all dev videos, 8/6, yolo11m.
2. Reproduce the section 2 table (same videos, windows and tracks). Explain any difference.
3. Distributions per class group (person, vehicle): travel and shape on **busy** vs **quiet** windows (Stage 3c's label-based split: busy = overlaps a UCA event by ≥ min(1 s, duration)). One figure. This shows where thresholds can separate jitter from activity.
4. ID-switch check: how many entries/exits come from tracks shorter than `min_track_s`, and how many tracks per video (Stage 1 already logs this).
5. **Stop and show me** the table, the figure and your proposed threshold grid for Part B.

### Part B — Sweep: coverage and skip rate (Stage 1b metrics)

1. Add mode `track` (name to confirm) to `select_windows`, configured like the other modes; add a new sweep file (`configs/sweeps/gate_track_v1.yaml`), not an edit of `gate_v1.yaml`. Grid to propose in Part A; roughly: `travel_min` × `shape_min` (including off) × entry/exit on/off × `min_conf` × class set (pv, pva) × heartbeat on/off. Keep it to about 30–60 settings. Thresholds are **absolute, object-relative numbers**, not dev quantiles.
2. Include the references on the same tables and plots: `none`, `default`, the detector-presence settings `det_c0.3_f2_pva_hb1` / `_hb0`, and Stage 1b's motion Pareto front.
3. Report per setting: coverage recall@0.5, recall_any, skip rate (Stage 1b definitions), and **keep rate on busy and on quiet windows** (Stage 3c split). The quiet keep rate is where cost goes on a real camera.
4. Pareto front (coverage vs skip) and the trade-off plot in Stage 1b's style.
5. Run the existing-gates reproduction check (section 0).

### Part C — Shortlist (stop for my approval)

Propose about 6–8 track settings spread along the skip axis, each with heartbeat on and off where swept, plus `none`, `default` and `det_c0.3_f2_pva_hb1` as references. Table: id, parameters, skip rate, coverage@0.5, busy/quiet keep rate, why it's on the list. **Wait for my approval.** Put the approved list in config, not in code.

### Part D — Caption recall and cost (reuse Stage 3c)

1. Extend `gate_impact` so a shortlist entry can be a track gate (config entry with its parameters, checked against the Part B `settings.csv` like Stage 3c checks Stage 1b). Don't change Stage 3c's existing behaviour or results.
2. **Dry run first:** new judge calls (inputs not in the cache), cost estimate from Stage 3c's measured cost per call, 3 example partly-gated events (dense input, gated input, both answers). **Wait for my go-ahead.**
3. Then judge, metrics and report, as in Stage 3c: caption recall and share of dense for both models, anomaly-event recall, outcome counts, lost and gained events, Gemini $ and Qwen GPU-h per camera-day, cost sensitivity (scenarios A and B), heartbeat floor, paired bootstrap (gated − dense; track gate − detector presence at similar skip).
4. In scenario B (truly still quiet footage), a track gate keeps only heartbeat windows even with parked cars in view, unlike detector presence: say so, and show the projected costs side by side.

### Part E — Failure analysis

For every event lost by the shortlisted track gates (described dense, not under the gate), classify why: **not detected** (no box of the gate's classes overlaps the event's windows), **detected but inactive** (boxes exist, signals below threshold), **gated out by tracker trouble** (e.g. the active track was too short), or **judge_no** (kept windows, judge says no). Give counts per gate and 3–5 examples. Call out events with no person or vehicle at all (fire, smoke, falling objects): only the heartbeat can catch those.

## 6. Don't compute

New captions; pixel-motion thresholds inside the new mode; settings outside the approved sweep and shortlist; test-split data; retrieval or agent metrics; a recommended "best" gate.

## 7. Outputs

- Code: the new mode in `ingest/gate.py` (with its config model), a small module for the track signals (e.g. `ingest/track_activity.py`), the sweep file, and the `gate_impact` extension. Config sections as needed; no hard-coded thresholds, paths or class lists.
- Run folders: `runs/gate_eval/<id>/` (Part B, Stage 1b layout) and `runs/gate_impact/<id>/` (Part D, Stage 3c layout), each with `manifest.json` (git commit, config hash, sweep file hash, input file hashes, judge model and prompt version where used).
- `summary.md` in the Part D run: headline sentence per shortlisted gate ("Gate G skips S% of windows, keeps X% of Gemini's dense caption recall (Y% for Qwen), and costs $Z per camera-day on dev, $A–$B on a 10%-busy camera"); per-gate table with the references; busy/quiet keep rates; Pareto plots; failure analysis; bootstrap; caveats (thresholds chosen on dev even if object-relative; 5 fps tracking; YOLO misses small, distant and dark objects; ID switches; few normal videos; judge agreement 72.5%); "Notes for later" (long real footage, including night, to measure real skip rates and quiet keep rates).
- **Tests** (pytest, small, synthetic boxes): travel and shape are scale-invariant (the same motion with boxes twice as big gives the same values); a jittering box (±1 px) stays below the lowest swept thresholds; one outlier box doesn't trigger travel (p90); entry/exit at the video's first or last frame doesn't count, and tracks shorter than `min_track_s` don't count; heartbeat windows are kept when the heartbeat is on; existing modes give identical keep decisions (small fixture) and the full Stage 1b reproduction check passes.

## 8. Order of work and stop points

1. Plan → **wait for approval.**
2. Part A signals, sanity table, distributions, proposed grid → **wait for approval.**
3. Part B sweep + reproduction check; Part C shortlist → **wait for my approval of the list.**
4. Part D dry run → **wait for go-ahead.**
5. Part D judge, metrics, report; Part E → show me `summary.md`. **Don't commit; ask.**
