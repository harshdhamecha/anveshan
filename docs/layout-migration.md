# Layout migration: `runs/` and `data/perception/` (applied 2026-12-17)

Written 2026-12-17 from a read-only survey of every folder; reviewed and **applied 2026-12-17** with
`scripts/migrate_layout_v1.py` (108 moves, 1,386 files; content hashes identical before and after, except
the two HTML pages whose relative links were rewritten). Kept as the record of where each folder went. `runs/` is gitignored, so git cannot undo these moves; the migration script will read
the tables below, refuse to overwrite anything, and check that file counts match after the move.

## Rules

1. Top-level names match `data/`: `perception`, `gate`, `captions`, `judge`.
2. Each qualifier (step, model, tag, grid, split, sweep, prompt version) is its own folder level,
   in the order stage → step → model/tag → grid → split → run.
3. The last folder is only `<ts>_<git>`. Runs from before the hash was recorded in folder names
   (Dec 10 perceive/windows/gate) keep just `<ts>`; their logs record no commit, and none is invented.
4. A split level only where the command takes `--split` (perceive, windows, gate, gate_eval, caption,
   viewer). Commands fixed to dev in config/code (caption_metrics, gate_impact, track_gate, judge_select,
   qwen_tuning, anomaly_labels) get no split level.
5. Runs that are replaced or throwaway go to `runs/_superseded/` under their new path. Nothing is deleted.

Every existing run is dev: perceive summaries have 32 rows, and the captioning/gate_eval/caption_metrics
manifests say `split: dev`. The test split has not been run yet.

## Target layout

```
runs/
  perception/
    perceive/<model>/<split>/<ts_git>/
    windows/<model>/<grid>/<split>/<ts_git>/
  gate/
    apply/<model>/<grid>/<split>/<ts_git>/
    sweep/<sweep_file>/<split>/<ts_git>/
    sweep/track_signals/<ts_git>/
    sweep/track_compare/<ts_git>/
    impact/<motion|track>/<step>/<ts_git>/
  captions/
    models/<tag>/<grid>/<split>/<ts_git>/
    viewer/<split>/index.html
    metrics/<step>/<ts_git>/
    anomaly_labels/<step>/<ts_git>/
    tuning/<model>/<session>/
  judge/
    selection/prompt_v<N>/<ts_git>/
    selection/labeling/
  _superseded/            (same sub-paths)
data/perception/<model>/<split>/<video_id>/
```

## 1. `runs/` mapping (44 entries, all of them)

Paths are relative to `runs/`. **S** = goes under `_superseded/`.

**Deleted 2026-12-17:** `runs/_superseded/` (the 8 **S** rows: 5–7, 12, 17, 24–26; 812 KB) was removed after a
re-check: #12 and #17 are byte-identical to #13 and #18 in every data file, and the others are gate logs
replaced by the track gate or aborted / smoke-test caption runs. Nothing in code, config, docs or `eval/`
referred to them.

| # | Current | New | | Evidence |
|---|---|---|---|---|
| 1 | `perceive/20261210-175544_yolo11m` | `perception/perceive/yolo11m/dev/20261210-175544` | | summary.csv: 32 dev videos |
| 2 | `perceive/20261210-175550_yolo11l` | `perception/perceive/yolo11l/dev/20261210-175550` | | summary.csv: 32 dev videos |
| 3 | `windows/20261210-175808_yolo11m` | `perception/windows/yolo11m/W4_S3+W8_S6/dev/20261210-175808` | | one run wrote both grids (log: 32 × `windows_W4_S3` + 32 × `windows_W8_S6`) |
| 4 | `windows/20261210-175809_yolo11l` | `perception/windows/yolo11l/W4_S3+W8_S6/dev/20261210-175809` | | same |
| 5 | `gate/20261210-175810_yolo11l` | `gate/apply/yolo11l/W8_S6/dev/20261210-175810` | S | mode motion_and_detector (log line 1: W=8 S=6); replaced by the track gate |
| 6 | `gate/20261210-175810_yolo11m` | `gate/apply/yolo11m/W8_S6/dev/20261210-175810` | S | same |
| 7 | `gate/20261211-061626_yolo11m_W8_S6` | `gate/apply/yolo11m/W8_S6/dev/20261211-061626` | S | mode motion, heartbeat off; replaced by the track gate |
| 8 | `gate/20261216-123727_9a3da43_yolo11m_W8_S6` | `gate/apply/yolo11m/W8_S6/dev/20261216-123727_9a3da43` | | mode track (current gate, 0010) |
| 9 | `gate_eval/20261210-185326_00491d5` | `gate/sweep/gate_v1/dev/20261210-185326_00491d5` | | manifest sweep_sha256 044c43… = `configs/sweeps/gate_v1.yaml`; config refs ×2 |
| 10 | `gate_eval/20261215-124029_55d751a` | `gate/sweep/gate_track_v1/dev/20261215-124029_55d751a` | | sweep_sha256 51e3aa… = `gate_track_v1.yaml`; config ref |
| 11 | `track_gate/20261215-121453_55d751a_signals` | `gate/sweep/track_signals/20261215-121453_55d751a` | | concept doc track-gate-signals |
| 12 | `track_gate/20261215-124208_55d751a_compare` | `gate/sweep/track_compare/20261215-124208_55d751a` | S | all CSVs identical to #13; only `tradeoff_track.png` differs; #13 is later |
| 13 | `track_gate/20261215-124327_55d751a_compare` | `gate/sweep/track_compare/20261215-124327_55d751a` | | |
| 14 | `gate_impact/20261214-172515_217d9c9_shortlist` | `gate/impact/motion/shortlist/20261214-172515_217d9c9` | | |
| 15 | `gate_impact/20261214-174309_217d9c9_dryrun` | `gate/impact/motion/dryrun/20261214-174309_217d9c9` | | |
| 16 | `gate_impact/20261214-180651_217d9c9_judge` | `gate/impact/motion/judge/20261214-180651_217d9c9` | | judge results behind #18 |
| 17 | `gate_impact/20261215-095716_217d9c9_metrics` | `gate/impact/motion/metrics/20261215-095716_217d9c9` | S | replaced by #18 (same outputs + `cost_sensitivity.csv`); unreferenced |
| 18 | `gate_impact/20261215-104730_55d751a_metrics` | `gate/impact/motion/metrics/20261215-104730_55d751a` | | concept doc motion-gate-quantiles |
| 19 | `gate_impact_track/20261215-125335_55d751a_dryrun` | `gate/impact/track/dryrun/20261215-125335_55d751a` | | |
| 20 | `gate_impact_track/20261215-125952_55d751a_judge` | `gate/impact/track/judge/20261215-125952_55d751a` | | |
| 21 | `gate_impact_track/20261215-130058_55d751a_metrics` | `gate/impact/track/metrics/20261215-130058_55d751a` | | decision 0010 + 3 concept docs |
| 22 | `captioning/20261211-094637_38e7f68_gemini-3.8-flash_W8_S6` | `captions/models/gemini-3.8-flash/W8_S6/dev/20261211-094637_38e7f68` | | Stage 2; Stage 3b's `stage2_run_dir` |
| 23 | `captioning/20261211-094637_38e7f68_qwen3vl8b-fp8_W8_S6` | `captions/models/qwen3vl8b-fp8/W8_S6/dev/20261211-094637_38e7f68` | | Stage 2 (Qwen v1) |
| 24 | `captioning/20261215-213457_dd49886_qwen3vl8b-fp8-x2-v2_W8_S6` | `captions/models/qwen3vl8b-fp8-x2-v2/W8_S6/dev/20261215-213457_dd49886` | S | 1-line log: stopped after the server check |
| 25 | `captioning/20261215-213500_dd49886_qwen3vl8b-fp8-x2-v2_W8_S6` | `captions/models/qwen3vl8b-fp8-x2-v2/W8_S6/dev/20261215-213500_dd49886` | S | same |
| 26 | `captioning/20261215-213507_dd49886_qwen3vl8b-fp8-x2-v2_W8_S6` | `captions/models/qwen3vl8b-fp8-x2-v2/W8_S6/dev/20261215-213507_dd49886` | S | smoke test: 1 video, 3 windows |
| 27 | `captioning/20261215-213814_2292bf6_qwen3vl8b-fp8-x2-v2_W8_S6` | `captions/models/qwen3vl8b-fp8-x2-v2/W8_S6/dev/20261215-213814_2292bf6` | | decision 0009 |
| 28 | `captioning/viewer/index.html` | `captions/viewer/dev/index.html` | | built Dec 11 from dev (the default; no test captions existed) |
| 29 | `caption_metrics/20261214-155127_93b87a1_dryrun` | `captions/metrics/dryrun/20261214-155127_93b87a1` | | |
| 30 | `caption_metrics/20261214-161439_93b87a1_checks` | `captions/metrics/checks/20261214-161439_93b87a1` | | |
| 31 | `caption_metrics/20261214-161448_93b87a1_judge` | `captions/metrics/judge/20261214-161448_93b87a1` | | config refs ×2 |
| 32 | `caption_metrics/20261214-161859_93b87a1_metrics` | `captions/metrics/metrics/20261214-161859_93b87a1` | | config refs ×2 + concept doc |
| 33 | `caption_metrics/20261215-221453_2292bf6_checks` | `captions/metrics/checks/20261215-221453_2292bf6` | | 0009 rerun chain |
| 34 | `caption_metrics/20261215-221502_2292bf6_judge` | `captions/metrics/judge/20261215-221502_2292bf6` | | 0009 rerun chain |
| 35 | `caption_metrics/20261215-221557_2292bf6_metrics` | `captions/metrics/metrics/20261215-221557_2292bf6` | | decision 0009 |
| 36 | `anomaly_labels/20261214-141714_b384bd9` | `captions/anomaly_labels/draft/20261214-141714_b384bd9` | | named in `eval/uca_dev_anomaly_labels_v1–v3.json` (see note A) |
| 37 | `anomaly_labels/20261214-153825_b384bd9_reanswer_v2` | `captions/anomaly_labels/reanswer_v2/20261214-153825_b384bd9` | | |
| 38 | `tuning/qwen/2026-12-15_1408` (whole session) | `captions/tuning/qwen/2026-12-15_1408` | | decision 0009; contents unchanged (note B) |
| 39 | `tuning/gemini/2026-12-15_1408` (whole session) | `captions/tuning/gemini/2026-12-15_1408` | | holds `stage2_v1` (= experiment check_gemini-v1) |
| 40 | `judge_select/20261212-134853_8eba9aa` | `judge/selection/prompt_v1/20261212-134853_8eba9aa` | | run_manifest judge_prompt v1 (Haiku + Sonnet); decision 0008 |
| 41 | `judge_select/20261212-175621_305adc8` | `judge/selection/prompt_v2/20261212-175621_305adc8` | | prompt v2; decision 0008 |
| 42 | `judge_select/20261212-181926_305adc8` | `judge/selection/prompt_v3/20261212-181926_305adc8` | | prompt v3 (chosen); decision 0008 |
| 43 | `judge_select/label.html` | `judge/selection/labeling/label.html` | | labelling page (`judge_select label`) |
| 44 | `judge_select/judge_select.log` | `judge/selection/labeling/judge_select.log` | | shared log of sample/label/relabel/report |

Superseded: 8 entries (#5, 6, 7, 12, 17, 24, 25, 26). None is referenced by a config, decision,
concept doc or eval file.

## 2. `data/perception/` mapping (64 folders)

| Current | New | Count |
|---|---|---|
| `data/perception/yolo11m/<video_id>/` | `data/perception/yolo11m/dev/<video_id>/` | 32 |
| `data/perception/yolo11l/<video_id>/` | `data/perception/yolo11l/dev/<video_id>/` | 32 |

Checked: each model folder holds exactly the 32 dev ids of `eval/videos_v1.json`, with no loose files.
Each video folder is moved whole (frames/detections/tracks parquet, windows tables, meta.json,
overlay_mask.png, debug.mp4 where present). Tonight's test run would then write `<model>/test/<video_id>/`.

Video ids (each with the `_x264` suffix; the same 32 for both models): Abuse037, Arrest044, Arrest051,
Arson020, Arson022, Assault030, Assault035, Burglary079, Burglary083, Explosion011, Explosion015,
Fighting039, Normal_Videos_926, Normal_Videos_930, Normal_Videos_932, Normal_Videos_933,
Normal_Videos_934, Normal_Videos_939, Normal_Videos_941, Normal_Videos_944, RoadAccidents111,
RoadAccidents123, Robbery088, Robbery097, Shooting039, Shooting046, Shoplifting036, Shoplifting039,
Stealing088, Stealing091, Vandalism036, Vandalism038. The script moves exactly the dev split of
`eval/videos_v1.json` and fails if anything else is present.

## 3. Code changes this needs

| Area | Change |
|---|---|
| `ingest/runlog.py` | `new_run_dir(runs, *parts)` → `runs/<parts…>/<ts>_<git>/`; `start_run` takes a separate log name (today it writes `<command>.log`, which breaks with a nested command). `perception_root` gains the split; a helper `video_dir(s, model, split, video_id)`. |
| Perception callers | 20 `perception_root(...)` calls in 12 files pass a split: `args.split` where the command has one, `"dev"` in the dev-only analysis code (gate_eval, track_gate, gate_impact, caption_metrics, judge_select). |
| `perceive.py`, `windows.py`, `gate.py` | `start_run` parts: `perception/perceive/<model>/<split>`, `perception/windows/<model>/<grid>/<split>`, `gate/apply/<model>/<grid>/<split>` |
| `gate_eval.py` | `gate/sweep/<sweep file stem>/<split>` |
| `track_gate.py` | `gate/sweep/track_signals`, `gate/sweep/track_compare`; `latest_sweep_run` looks in `gate/sweep/<stem>/dev`; `latest_run_in` becomes "newest folder in a path" |
| `gate_impact.py` | `RUNS` → `gate/impact/motion` or `gate/impact/track`, plus the step |
| `caption/__main__.py` | `captions/models/<tag>/<grid>/<split>`; the Gemini-version check reads the same folder |
| `caption/viewer.py` | output `captions/viewer/<split>/index.html`; `latest_ops` reads `captions/models/<tag>/<grid>/<split>` |
| `caption_metrics.py` | `captions/metrics/<step>`; `stage2_run_dir` reads `captions/models/<tag>/<grid>/dev` (this also fixes test runs being picked as "latest" for dev); `anomaly_labels` html glob |
| `anomaly_labels.py` | `captions/anomaly_labels/draft`, `…/reanswer_v<N>` |
| `qwen_tuning.py` | `session_root` → `captions/tuning/<model>` |
| `judge_select.py` | `judge/selection/prompt_v<N>` for runs, `judge/selection/labeling` for the shared log and html |
| `configs/default.yaml` | 7 run paths (#9, #10, #31, #32) and the `paths.runs` / `paths.perception` comments |
| Tests | updated paths; new tests for `new_run_dir` parts and the perception split |

Every lookup becomes "newest folder inside a known path", so the suffix globs (`*_{tag}_{grid}`,
`*_{suffix}`) go away.

## 4. Docs and files

- **Updated:** decisions 0008, 0009, 0010; concept docs caption-recall-and-coverage, cost-model,
  motion-gate-quantiles, track-gate-signals; README; module docstrings (perceive, windows, track_activity,
  debug_video, gate_eval); `docs/plan-dec16-31.md`.
- **Not updated:** `docs/prompts/*`, which are historical specs of what was asked at the time; manifests
  inside old run folders (they record where they were written).
- **Note A:** `eval/uca_dev_anomaly_labels_v1/v2/v3.json` name `runs/anomaly_labels/20261214-141714_b384bd9`.
  CLAUDE.md forbids editing `eval/*_v<N>.json`, so they keep the old path. This file (row #36) records
  where it went.
- **Note B:** a tuning session is kept as one folder. Its 16 experiment folders, `all_experiments.md`,
  `summary.md`, round and compare files refer to each other by experiment name, so splitting it
  would break the round, compare and table logic. It is named `<ts>` (no git) as created.

## 5. Order and checks

1. Code + tests (no moves); `uv run pytest`, `uv run ruff check`.
2. A dry run of the script prints all 44 + 64 moves and checks that no target exists.
3. Move; check file counts per entry before and after.
4. Rerun the readers: Stage 3b `stage2_checks` (both models pass), `qwen_tuning table` (old columns
   identical), the viewer for one video, `gate_impact` / `track_gate` run lookups, and a cache-hit check
   of the dev captions.
5. Then perceive → windows → captioning on test, writing to the new paths.
