# Stage 3b — Caption-stage metrics (Qwen3-VL-8B vs Gemini 3.8 Flash)

## 0. How to work (read first)

- **Start in plan mode.** Read the repo, then present a plan and **wait for my approval** before writing code.
- **Don't assume. Ask.** If a file, column, threshold or config value isn't where this prompt says, or the prompt is ambiguous, stop and ask. Don't invent a substitute.
- **Explain as you go.** I'm learning while building. When you make a design choice (data structure, statistic, threshold), say in 2–3 sentences what it is and why, with a concrete example from our data.
- **Strict scope.** This stage only. No Qwen tuning experiments, no new captioning runs, no indexing, retrieval, agent or MCP work. If something later would be useful, write it in `summary.md` under "Notes for later" and don't build it.
- **Environment.** Use the app uv env at the repo root. **Never touch `serving/` or `~/serving/.venv`.** vLLM is not needed for this stage.
- **Secrets** come from `.env` (Anthropic API key). Never print them or write them into logs or manifests.
- **Never commit without asking me.**
- **Don't over-engineer.** Use plain pandas, numpy and small functions. No new frameworks.

**Terminology used throughout:** *anomaly videos* are the dev videos in any of the 13 UCF-Crime categories; *normal videos* are the Normal category. *Anomaly events* are UCA sentences labeled `anomaly` in Part A.

## 1. Goal

Show with numbers, and without retrieval, which captioner describes dev events better and at what cost. The headline sentence the report should support is:

> "Qwen reaches X% of Gemini's caption recall at zero per-call cost, vs $Y per camera-day for Gemini."

Scope: **dense captions (no gate), all 32 dev videos, both models, 8/6 grid only.** The 4/3 grid no longer exists; ignore any leftovers of it.

## 2. Inputs (confirm each exists before planning; ask if not)

- `eval/videos_v1.json`: dev/test split. Use dev only. **Do not read any test-video data.**
- `data/annotations/uca/dev_v1.json`: UCA dev events (`duration`, `timestamps`, `sentences`, paired by position).
- Stage 2 outputs per model: `events.parquet`, `windows.parquet`, `ops_summary.csv`, the per-window caption cache, and any per-call logs or run metadata Stage 2 kept.
- Stage 1 outputs: per-frame detections (all COCO classes, confidences), motion signals (frame-diff, MOG2), window tables for the 8/6 grid, `select_windows()` and its default motion threshold.
- Stage 3a: `src/anveshan/eval/judge.py` plus the pinned judge config (**Claude Sonnet 5.5**: exact model ID, judge prompt version, temperature/settings) and the anomaly/normal labels Claude Code already produced for the 3a sample (3a may have called them crime/other; treat crime = anomaly, other = normal).
- Stage 1b's duration buckets. **Reuse them** so the tables line up across stages.

## 3. Part A — Anomaly/normal label for every dev UCA sentence

**Why:** UCA has no per-sentence anomaly flag. Without it, the only anomaly metric is "did any window in an anomaly video get flagged", which says nothing about timing. With these labels you can check whether the window that contains the anomaly itself was flagged.

1. **Normal videos:** every sentence is automatically `normal`. Don't label them by hand.
2. **Anomaly videos:** reuse the 3a labels where they exist. Label the rest yourself in-session (no API calls), same definition as 3a: `anomaly` = the sentence describes the abnormal act itself (any of the 13 categories). Lead-up, aftermath and bystander actions are `normal`. Add `uncertain: true` when the sentence alone doesn't settle it.
3. **Verification page** (a single static HTML file, like 3a's):
   - Show all `anomaly` labels, all `uncertain` labels, and a seeded random sample of 30 `normal` labels from anomaly videos.
   - For each item show the video category, the previous sentence, **the sentence**, and the next sentence (context, text only), plus buttons **Anomaly / Normal / Unsure**.
   - Export my answers to a JSON file I download and put back in the repo.
4. Merge my answers over your labels. For items I mark `Unsure`, use `normal` and keep a flag so they can be excluded in a sensitivity check.
5. Write the final file to `eval/uca_dev_anomaly_labels_v1.json` (immutable once written; changes mean `v2`). Include the counts: anomaly / normal / changed by me / unsure.
6. **Stop and show me the counts** before Part B uses them.

Text-only labels inherit UCA's wording ("a man walks to the counter" is `normal` even if a robbery follows). That's fine here. Mention it once in `summary.md`.

## 4. Part B — Caption recall (judge)

For each UCA dev event and each model:

1. **Windows shown to the judge:** every 8/6 window overlapping the event by **≥ min(1 s, event duration)**.
2. **Render captions in one neutral plain-text format** that is identical for both models: one line per caption event, fields in a fixed order (`who | action | objects | where`). No model names, no raw JSON, no `phase`, no `anomaly`, no `scene` unless 3a's judge prompt used it (**check and ask**). The goal is that layout doesn't reveal the model. Order captions by window time. Don't show timestamps.
3. **Judge call:** reuse `judge.py` and the pinned config from 3a unchanged. Input: the UCA sentence plus the rendered captions. Output: `described` (yes/no), `matched_event` (index or null), `actor_ok`, `action_ok`, `object_ok` (diagnostic only), `reason` (short). If 3a's judge prompt doesn't have exactly these fields, **show me the difference and ask** before changing anything. A judge-prompt change is a new version.
4. **Edge cases**, each counted separately in the report:
   - event with no overlapping window (grid ceiling): excluded from recall, counted
   - all overlapping windows invalid or empty: counts as **not described**, counted
5. **Cache** every judge call keyed by (judge model ID, judge prompt version, event ID, hash of the rendered captions). Reruns must not re-bill.
6. **Before the full run:** dry-run on 2 dev videos, show me 5 judge inputs and outputs, and print the estimated number of calls and the cost. **Wait for my go-ahead.**
7. **Report recall:** overall, anomaly events only (from Part A), by category, by duration bucket. Next to every recall number, show **captions shown per event** (mean). Long events overlap more windows, so the judge gets more text to match against. Both models see the same windows, so the comparison stays fair, but absolute recall for long events is generous and the reader should see why.

## 5. Always report three numbers together

Recall alone rewards wordy captions. Every headline table shows, per model:

- **caption recall** (Part B)
- **hallucination proxy** (Part C)
- **events per window** (mean, plus the share of windows with 0 events)

## 6. Part C — Hallucination proxy (automatic)

1. **Quiet window:** in every sampled frame of the window, Stage 1 found no `person` detection with conf ≥ 0.4, **and** motion is below the threshold the motion gate uses by default in `select_windows()`. In other words, "near-zero motion" means "the motion gate would skip it". If that threshold isn't a single clear value, ask.
2. **Flagged window:** a quiet window whose caption contains an event where `who` refers to a person and `action` is non-empty. Use a simple keyword rule for "refers to a person" (person, man, woman, boy, girl, people, customer, shopkeeper, …). Show me the list. No LLM here.
3. **Proxy** = flagged windows / quiet windows, per model. Report both counts, not only the rate.
4. **Spot-check page:** 10 seeded-random flagged windows per model. For each, show the window clip (or frames) and the caption, with buttons **Detector missed a person / Invented person / Unsure**. Report the split. This tells us whether the proxy measures hallucination or just YOLO failing at night.

## 7. Part D — Anomaly metrics

Uses the `anomaly` field on caption events and the Part A labels.

- **Anomaly-event recall:** share of anomaly-labeled UCA events where at least one overlapping window has an event with `anomaly = true`. This is the main anomaly number.
- **Normal videos:** false alarms per hour, computed as the union of flagged window seconds (overlaps counted once) divided by footage hours; and the share of normal videos with any flag.
- **Anomaly videos, secondary:** share of videos with any flag; and the share of flagged seconds that fall outside anomaly-labeled events. Call this "outside labeled anomalies", **not** false positives, because it includes lead-up and unlabeled acts.
- State plainly that there are only about 8 normal dev videos, so normal-video numbers are rough.

## 8. Part E — Reliability and cost (from Stage 2's records)

**Why reuse Stage 2's records instead of re-measuring:** the captions we score are the ones Stage 2 produced, so the cost and reliability of *that* run are the right numbers. A new run would produce different captions. But first check that the records are trustworthy.

**8.1 Checks first** (report each as pass/fail, and stop and ask if any fails):

1. **Coverage:** exactly one final record per (model, window) for all 32 dev videos on the 8/6 grid. Windows served from cache, or from an earlier partial run, must not be missing or counted twice. Retries are counted as retries, not as extra windows.
2. **Gemini thinking tokens:** thinking is on (level low), and Google bills thinking tokens at the output price. Check whether the recorded output tokens include them (e.g. a separate thinking-token field in the API's usage metadata). If they weren't recorded, **say so and ask**. Don't estimate.
3. **Run conditions:** find the concurrency / batch settings each model ran with (vLLM settings for Qwen, number of parallel requests and any rate-limit backoff for Gemini). If they weren't recorded, say so.

**8.2 Report** per model: output validity rate, retries, within-window duplicate events, empty windows, input/output (and thinking) tokens per window, phase distribution (early/middle/late).

**8.3 Speed**, reported carefully:
- Report **throughput** (windows per minute and footage-hours processed per wall-clock hour) alongside the run settings, not only mean per-call latency. With concurrent requests, per-call latency and throughput tell different stories.
- Label the Qwen-vs-Gemini speed comparison as **indicative only**: Gemini's speed depends on network and API load on that day, and Qwen's on the vLLM settings.

**8.4 Cost:**
- Gemini: **headline at the steady-state price $1.50 / $7.50 per 1M input/output tokens.** Show the introductory price ($0.75 / $3.75, valid until Dec 31, 2026) as a footnote. Put both prices in `configs/default.yaml`, not in code.
- Qwen: no per-call cost. Report **GPU time per hour of footage from the run's wall-clock time**, not the sum of per-request latencies (with concurrent requests, summed latencies overcount GPU time).
- Report cost per hour of footage and **per camera-day (24 h)**. Label these as **dense, no gate: an upper bound**. Gating will reduce them later.

## 9. Part F — Statistics

- **Paired bootstrap over videos** for every Qwen-vs-Gemini difference: recall (all events and anomaly events), hallucination proxy, events per window, anomaly-event recall, normal false alarms per hour. Resample the 32 dev videos with replacement, recompute both models on the same resample, take the difference. 2,000 resamples, fixed seed. Report the difference and its 95% CI. Explain in `summary.md`, with one example, why we resample videos and not events (events within a video aren't independent).
- **Raw win/loss counts:** events Gemini described and Qwen missed, the reverse, both, neither. List the Gemini-only and Qwen-only events (video, time, sentence, judge reasons) in a CSV for me to browse.
- **Sensitivity:** recompute anomaly-event recall excluding the items I marked `Unsure` in Part A. One line in the report.

## 10. Don't compute

BLEU/ROUGE/METEOR/CIDEr/BERTScore against UCA; caption precision against UCA (UCA isn't exhaustive); LLM 1–10 quality scores; model-vs-model agreement as accuracy; phase accuracy (that belongs to retrieval evaluation).

## 11. Outputs

- Code under `src/anveshan/eval/` (e.g. `caption_metrics.py`, `anomaly_labels.py`), with a CLI entry point.
- Run folder `runs/<id>/`:
  - `manifest.json`: git commit, config hash, judge model ID and prompt version, label file version, prices used, seed, input file hashes
  - metric tables as CSV
  - the two HTML pages (Part A verification, Part C spot-check)
  - `summary.md`
- `summary.md` structure: the headline sentence with numbers filled in; the three-number table; recall by category and duration bucket; hallucination spot-check result; anomaly metrics; Stage 2 record checks (8.1); reliability, speed and cost; bootstrap table; caveats (text-only labels, few normal videos, generous recall for long events, dense cost is an upper bound, speed is indicative); "Notes for later".
- **Tests** (pytest, small): the overlap rule including the `min(1 s, duration)` case; the quiet-window rule; the union-of-seconds false-alarm calculation; that the bootstrap resamples the same videos for both models; that the rendered judge input is identical in format for both models.

## 12. Order of work and stop points

1. Plan → **wait for approval.**
2. Part A labels + verification page → **stop; I verify; you show the counts.**
3. Part B dry run on 2 videos + cost estimate → **wait for go-ahead.**
4. Part E checks (8.1) → **stop if any fails.**
5. Full Part B, then Parts C–F → **stop before the spot-check; I label 10+10 windows.**
6. Final report → show me `summary.md`. **Don't commit; ask.**
