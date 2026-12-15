# Stage 3c — Gate impact on captions and cost (Qwen3-VL-8B and Gemini 3.8 Flash)

## 0. How to work (read first)

- **Start in plan mode.** Read the repo (especially Stage 1b `gate_eval` / `gate_sweep`, `select_windows`, and Stage 3b `caption_metrics`), then present a plan and **wait for my approval** before writing code.
- **Don't assume. Ask.** If a file, column, setting or config value isn't where this prompt says, or the prompt is ambiguous, stop and ask. Don't invent a substitute.
- **Explain as you go.** I'm learning while building. When you make a design choice (data structure, statistic, rule), say in 2–3 sentences what it is and why, with a concrete example from our data.
- **Strict scope.** This stage only. **No new captioning runs** (no vLLM, no Gemini calls), no Qwen tuning, no indexing, retrieval, agent or MCP work, no 4/3 grid, no test split. **Don't choose the gate for me**: report the trade-offs; I decide. Don't edit the `gate:` block of `configs/default.yaml` or `select_windows()`. If something later would be useful, write it in `summary.md` under "Notes for later" and don't build it.
- **Environment.** Use the app uv env at the repo root. **Never touch `serving/` or `~/serving/.venv`.**
- **Secrets** come from `.env` (Anthropic API key, for the judge only). Never print them or write them into logs or manifests.
- **Never commit without asking me.**
- **Don't over-engineer.** polars, numpy, matplotlib and small functions. Reuse Stage 3b's code (event loading, overlap rule, judge items, judge cache, bootstrap, interval helpers) instead of copying it.

## 1. Goal

Stage 3b measured both captioners **dense** (every window captioned): Qwen recall 0.44, Gemini 0.72, Gemini $46.64 per camera-day (an upper bound). Stage 1b measured gates only by **coverage** (do kept windows overlap the event?). Neither tells us what a gate does to **caption quality**. This stage answers:

> For each candidate gate: how much caption recall (and anomaly-event recall) does each model keep, and how much cost does it save?

The headline the report should support:

> "Gate G skips S% of windows, keeps X% of Gemini's dense caption recall (Y% for Qwen), and cuts Gemini's cost from $46.64 to $Z per camera-day."

One headline row per shortlisted gate, so I can choose.

## 2. Why no new captioning is needed (state this in `summary.md`)

Each window was captioned on its own, without seeing other windows. A gated run would caption exactly the kept windows, with the same inputs. So **gating = dropping the captions of skipped windows from the dense run**. The simulation is exact, except for sampling randomness: Qwen uses its default non-zero temperature, and a rerun would differ slightly even without a gate. Check this claim against the Stage 2 code: confirm that no window's prompt or clip depends on its neighbours. If it does, stop and ask.

## 3. Inputs (confirm each exists before planning; ask if not)

- Stage 3b: `src/anveshan/eval/caption_metrics.py`, `caption_stats.py`, the latest `runs/caption_metrics/*_judge/judge_results.parquet` and `*_metrics/` (dense reference numbers), labels `eval/uca_dev_anomaly_labels_v3.json`, and the `eval.caption_metrics` config (prices, person words, seed).
- Stage 2: `data/captions/<tag>/W8_S6/{windows,events}.parquet` for both models (8/6 grid, gate `none`, all 675 dev windows).
- Stage 1: `data/perception/yolo11m/<video>/windows_W8_S6.parquet` (Stage 2 read `windows_from: yolo11m.pt`; motion-only gates give identical results for yolo11l, as Stage 1b checked).
- Stage 1b: `configs/sweeps/gate_v1.yaml`, `src/anveshan/eval/gate_sweep.py` (setting expansion, quantile → threshold) and the latest `runs/gate_eval/*/settings.csv` (coverage recall and skip rate per setting).
- Judge: the pinned Stage 3a/3b judge (`judge.selected`, `judge.prompt_version`) and its cache under `data/judge/cache/`.

## 4. Part A — Shortlist of gates (stop for my approval)

Don't run all 58 sweep settings. Propose a shortlist of **about 8–12** settings on 8/6 + yolo11m:

1. `none` (the dense reference = Stage 3b)
2. the `default` gate from `configs/default.yaml`
3. Stage 1b's best-at-target setting(s) (`mot_dfp90_q10_hb0` at 0.95–0.99 coverage)
4. the **coverage Pareto front** from Stage 1b's `settings.csv` (coverage recall@0.5 vs skip rate), thinned to spread along the skip-rate axis (roughly 10%, 20%, 30%, 40%, 50%+ skip), with at least one motion-only, one detector-only and one motion_and_detector setting, each with and without heartbeat where Stage 1b swept it

Show me a table: setting id, mode, parameters, skip rate, Stage 1b coverage recall@0.5, and why it's on the list. **Wait for my approval.** Put the approved list in config (setting ids from Stage 1b, resolved to their exact parameters), not in code.

## 5. Part B — Caption recall under each gate

For every UCA dev event, each model and each shortlisted gate:

1. **Windows shown to the judge:** the event's overlapping windows (same rule as 3b: overlap ≥ min(1 s, event duration)) **that the gate keeps**. Same rendering (`format_captions`, judge prompt v3), so an event whose overlapping windows are all kept gives a byte-identical judge input to 3b and is a cache hit.
2. **Outcomes,** each counted separately per gate and model:
   - `gated_out`: the gate keeps none of the event's overlapping windows → **not described** (that's the cost of the gate; unlike 3b's `no_window`, it is *not* excluded from the denominator)
   - `no_captions`: kept windows exist but all failed or are empty → not described
   - `judge`: judged as in 3b
   The denominator is the same 239 events for every gate, so recall is comparable to the dense number.
3. **Dry run first:** count the new judge calls (inputs not in the cache) across the shortlist, estimate the cost from 3b's measured cost per call, and show me 3 examples of events whose input changed because the gate removed some (not all) of their windows: the dense input, the gated input, and both answers. **Wait for my go-ahead** before the full judge run.
4. **Report per gate × model:** caption recall, recall on anomaly events, the share kept of that model's dense recall, mean captions shown per event, and the outcome counts. Also report **coverage recall vs caption recall**: Stage 1b's coverage recall for the same gate next to the share of dense-described events still described. Explain the gap (an event can be covered by a kept window that doesn't show the action).
5. **Lost events:** a CSV per model of events described dense but not under each gate, with the reason (`gated_out` vs `judge_no`), the kept/total overlapping windows, sentence, category and duration. These tell us *what kind* of events a gate loses.

## 6. Part C — Other metrics under each gate

Same definitions as Stage 3b, computed on kept windows only:

- **Anomaly-event recall:** share of anomaly-labelled events where at least one **kept** overlapping window has an `anomaly = true` event.
- **Normal videos:** false alarms per hour and share of normal videos with any flag. These were 0 dense, so they stay 0; say so in one line rather than tabulating zeros.
- **Events per window** and share of empty windows, over kept windows.
- **Hallucination proxy:** report flagged windows that survive the gate, as counts. Important: 3b's "quiet" windows are by definition windows the *motion gate would skip*, so any motion gate removes them, apart from heartbeat windows. Say plainly that the proxy can't compare gates (it measures the same thing the gate filters on), and don't present a falling proxy as an improvement.

## 7. Part D — Cost and speed under each gate

From Stage 3b's per-window records (Part E there). No new measurements:

- **Gemini:** cost of the kept windows' recorded tokens (input + output + thinking), at the steady-state price (headline) and the introductory price (footnote), **per footage hour and per camera-day (24 h)**. Use each kept window's actual tokens, not mean × count.
- **Qwen:** GPU-hours per camera-day, scaled from 3b's wall-clock throughput by the kept-window share. State the assumption: throughput per window stays the same at lower load. It may not, because batching gets less efficient with fewer concurrent windows. Label this **indicative**.
- Note the heartbeat floor: with heartbeat on, at least one window every `heartbeat_s` is kept, so cost can't go below that floor. Give the floor in $ per camera-day.

## 8. Part E — Statistics

- **Paired bootstrap over videos** (2,000 resamples, fixed seed, the same 3b function): for each gate and model, **gated minus dense** caption recall and anomaly-event recall; and, per gate, **Qwen minus Gemini** caption recall (does the model gap change under gating?). Report the difference and 95% CI.
- **Does gating hurt one model more?** Per gate, the drop in recall for Qwen vs Gemini, with a bootstrap CI on the difference of drops. One line per gate.

## 9. Part F — Trade-off plot

One figure: x = Gemini cost per camera-day (steady price), y = caption recall; one point per gate per model (Qwen plotted at Gemini's x for that gate, or on a second axis of kept-window share; pick one and explain). Label the points with setting ids and mark the dense reference. Mark the Pareto-optimal gates for each model. Second figure: the same with anomaly-event recall.

## 10. Don't compute

New captions of any kind; Qwen prompt or parameter changes; gate settings outside the approved shortlist; test-split data; retrieval or agent metrics; a recommended "best" gate. Show the trade-offs and the Pareto set; I choose.

## 11. Outputs

- Code: `src/anveshan/eval/gate_impact.py` with a CLI (`shortlist`, `dryrun`, `judge`, `metrics`, `report`), reusing `caption_metrics` / `caption_stats` / `gate_sweep`. Config section `eval.gate_impact`.
- Run folder `runs/gate_impact/<id>/`:
  - `manifest.json`: git commit, config hash, shortlist (ids and resolved parameters), judge model ID and prompt version, labels file version, prices, seed, input file hashes (caption tables, Stage 1 windows, the 3b judge results used)
  - CSVs: per-gate headline table, recall by gate × model × group (anomaly/normal, category, duration bucket), outcome counts, lost events, bootstrap
  - the two plots
  - `summary.md`
- `summary.md` structure: the headline sentence per shortlisted gate; the per-gate headline table (skip rate, kept windows, caption recall and share of dense for each model, anomaly-event recall, Gemini $/camera-day, Qwen GPU-h/camera-day); the coverage-vs-caption-recall comparison; recall by category and duration bucket for the dense, default and Pareto gates; what kinds of events the gates lose (from the lost-events CSV, with 3–5 examples); the bootstrap tables; why the simulation is exact (section 2); caveats (Qwen speed scaling assumption, heartbeat floor, hallucination proxy not comparable across gates, few normal videos, judge agreement 72.5%, dev-only thresholds: quantile thresholds were computed on dev); "Notes for later".
- **Tests** (pytest, small): gating keeps a subset of the dense windows and matches `select_windows`; an event whose overlapping windows are all skipped is `gated_out` and counts as not described (not excluded); an event with all its windows kept produces a byte-identical judge input to 3b (so it is a cache hit); Gemini cost under a gate equals the sum over kept windows; the bootstrap pairs gated and dense on the same videos.

## 12. Order of work and stop points

1. Plan → **wait for approval.**
2. Part A shortlist table → **wait for my approval of the list.**
3. Part B dry run: new-call count, cost estimate, 3 example inputs → **wait for go-ahead.**
4. Full judge run, then Parts C–F.
5. Final report → show me `summary.md`. **Don't commit; ask.**
