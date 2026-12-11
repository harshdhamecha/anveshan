# Anveshan — Stage 2: Window captioning (Qwen3-VL via vLLM and Gemini Flash) + caption viewer

## Context and how to work

Anveshan answers investigation questions over CCTV footage. **Stage 1 is built** (`src/anveshan/ingest/`): it stores per-frame signals and window tables (`windows_W{W}_S{S}.parquet`) under `data/perception/<video_id>/`, and has `select_windows(windows_df, gate_config)` for gating. A gate evaluation exists in `src/anveshan/eval/`.

This task builds **Stage 2: captioning**. For each time window, send the video clip to a vision-language model (a model that takes video and returns text) and get back **structured JSON events** describing what happens. Two models are compared:

- **Qwen3-VL-8B-Instruct-FP8**, served locally by vLLM (OpenAI-compatible API on `localhost:8000`, started with `serving/serve.sh vl8b`).
- **Gemini Flash**, through Google's API.

It also builds an **HTML caption viewer** so I can inspect, window by window, what each model said about any video.

Ground rules:

1. **Start in plan mode.** Read `CLAUDE.md`, `docs/decisions/` (especially 0003 on frames per window), `docs/prompts/`, `configs/default.yaml`, the settings code, the Stage 1 code and outputs, `serving/serve.sh` (read only), and `eval/videos_v1.json`. Present a plan (files, data models, config keys, dependencies, the prompt text, open questions) and **wait for my approval before writing code.**
2. **Don't make assumptions; ask.** Especially about: the exact Gemini model name, Gemini pricing, how each model samples video frames, and anything in the repo that doesn't match this prompt. Batch questions.
3. **Explain as you go.** Comment the *why*; explain non-obvious choices in a sentence or two. I want to understand the design.
4. **Verify library behaviour instead of assuming it.** vLLM's and Gemini's handling of video input (frame sampling, fps metadata, size limits, structured-output support) changes between versions. Read the installed source or docs, run small checks, and tell me what you found.
5. **Stay in scope.** No SQLite/FAISS, no embeddings, no search, no agent, no metrics against ground truth. The viewer may *show* UCA sentences next to windows for eyeballing, but computes no scores.
6. **Environments:** the app uses the uv environment at the repo root. **Never install into or modify `~/serving/.venv` or anything in `serving/`.** The app talks to vLLM only over HTTP. Ask before adding dependencies (I expect `openai` for the vLLM client and `google-genai` for Gemini).
7. **Secrets:** the Gemini API key comes from `.env` (`GEMINI_API_KEY`); never log or print it.
8. **Don't commit without asking.** Suggest commit messages at milestones.

## Key decisions already made (follow these; ask if one seems wrong)

1. **Same input for both models.** Both models must see exactly the same frames for a window: same times, same resolution, same number of frames. Otherwise the comparison is unfair.
2. **Times come from the window, not the model.** In an earlier test, asking the model for exact timestamps produced invented 1-second rows. So each event gets only a coarse position within the window — `early`, `middle` or `late` — and the code converts that to times using the window's start and end (thirds of the window).
3. **Don't force `temperature=0` for Qwen.** It caused endless repetition loops in an earlier test. Use the model's recommended sampling (don't override temperature/top_p for vLLM unless you show me a reason), and enforce the JSON structure with a JSON schema instead. Make all sampling parameters configurable and record them.
4. **Captions are independent of the detector.** The model is not told about tracks or detections. Track IDs are attached later from Stage 1 data, not by the vision model. So captions don't depend on YOLO11m vs YOLO11l.
5. **Each window is captioned independently**: no context from neighbouring windows in the prompt. This is what lets us simulate any gate later by filtering dense captions. It also stops one bad caption from contaminating the following ones. Continuity across windows is handled later, not here: person identity comes from Stage 1 track IDs, the window overlap covers actions crossing a boundary, and a later text-only step groups consecutive captions into episodes.
6. **On dev, caption every window (gate `none`).** The gate is chosen afterwards. The CLI must still support captioning only the windows a gate keeps (`--gate config`), because that's how the product runs.

## Inputs

- Windows from Stage 1 for a given grid. Grids in use: **8 s windows with 6 s stride** and **4 s windows with 3 s stride**. Grid comes from the CLI (`--window 8 --stride 6`).
- Source videos (paths as Stage 1 resolved them; reuse Stage 1's loader, don't duplicate it).
- **Dev split only by default.** Refuse `--split test` unless `--allow-test` is passed, with a warning.
- UCA annotations at `data/annotations/uca/dev_v1.json` — **only for display in the viewer**.

## Step 1 — Window clips

For each window, extract the frames once and reuse them for both models:

- Sample at `captioning.fps` (default **2**; this is decision note 0003's open question, so keep it configurable). Use real frame timestamps (PTS), as Stage 1 does.
- Keep the native resolution (mostly 320×240) unless I approve a change; record the resolution sent.
- Encode the sampled frames as a small **model-input MP4** (H.264, `-preset veryfast`), whose playback rate equals `captioning.fps`, so each video frame is exactly one sampled frame. Store under `data/clips/model/W{W}_S{S}/fps{fps}/<video_id>/<window_idx>.mp4`.
- **Verify, for each model, that it uses every frame of this clip and doesn't subsample it further.** For vLLM, check how Qwen3-VL's video processor picks frames and what fps it assumes (read the code inside `~/serving/.venv` **without modifying it**; look at request-level options such as `mm_processor_kwargs`). For Gemini, check the API's default video sampling (it may default to 1 fps) and **set the fps explicitly in the request's video metadata** so it matches `captioning.fps`. Report the **effective number of frames each model actually sees** per window. If they can't be made equal, stop and ask.
- **Gemini media resolution:** set it explicitly from config (`captioning.gemini.media_resolution`, default the API's standard level, which on Gemini 3 models is about 70 tokens per video frame; `high` is about 280). Never rely on the API default, because defaults differ between model generations. Check the token count per window with the API's token counting and report it.
- The model-input clips are built from frames only, so they have **no audio track**. Confirm this, because Gemini bills audio tokens separately.
- Check request size limits (Gemini inline data limit, vLLM max-model-len of 8192 tokens for the 8B FP8 setup) and report the prompt tokens per window you observe.

## Step 2 — Prompt and schema

- Store the prompt as a versioned file: `docs/prompts/caption_v1.md` (system and user parts). The prompt version is part of the cache key; any edit means a new version file, never an in-place change.
- Write the prompt for CCTV: describe people by visible traits only (clothing, position, what they carry), never guess identity, age, ethnicity or intent; describe actions concretely; flag anything abnormal (theft, fighting, vandalism, accidents, fire, falls, weapons); **return an empty event list when nothing happens** rather than inventing activity; one event per distinct action, no repeats.
- Output schema (Pydantic model, also passed as a JSON schema to both APIs):

```json
{
  "scene": "short description of the setting (string)",
  "events": [
    {
      "who": "visible description of the actor(s)",
      "action": "what they do, concretely",
      "objects": ["objects involved"],
      "where": "where in the scene",
      "phase": "early | middle | late",
      "anomaly": true
    }
  ]
}
```

  - **No `confidence` field.** Confidence numbers written by the model are usually poorly calibrated, and every extra field is one more thing a smaller model can get wrong. If an anomaly score is needed later, it will come from token probabilities (vLLM can return them), not from a self-reported number.
  - **`phase` is an experiment, not a settled decision.** It maps to a third of the window (`early` = first third, and so on). The retrieval evaluation will later compare phase-based intervals against whole-window intervals; if phase doesn't help, it gets dropped. So store both the window interval and the phase interval for every event (see Step 4), and in the prompt, ask for the phase as "which third of the clip the action mainly happens in".
- Cap the number of events per window (`captioning.max_events`, default 5) and output tokens (`captioning.max_tokens`); propose values.
- Structured output: vLLM via `response_format` with a JSON schema; Gemini via its response schema / JSON MIME type. Verify both actually enforce the schema in the installed versions.

## Step 3 — Calling the models

- One async runner, with a small client class per model behind a shared interface (`caption(clip, prompt) -> result`), so adding a model later is one class.
- **Concurrency:** vLLM up to `captioning.vllm.concurrency` (default 16, matching `--max-num-seqs 16`); Gemini up to a configurable limit with exponential backoff on rate-limit (429) and server errors (5xx).
- **Validation:** parse with Pydantic. On invalid output, retry once with the same input; if it fails again, record the failure (raw text kept) and move on. Never crash the run on one window.
- **Before calling vLLM,** check that it's up and serving the expected model (`/v1/models`); if not, stop with a clear message telling me to run `serving/serve.sh vl8b`.
- **Cost guard for Gemini:** before a run, estimate cost from the number of windows and a measured token count per window, print it, and require `--yes` to proceed if it exceeds `captioning.gemini.cost_confirm_usd`. **Don't guess prices:** put the per-million-token prices in config and ask me to fill them in.
- Model names (vLLM served name, Gemini model ID) come from config. **Ask me for the exact Gemini model ID**; don't pick one. It should be a stable (non-preview) model ID, pinned exactly (no "latest" aliases), and recorded in the manifest.
- **Gemini thinking:** recent Flash models reason before answering by default, and those reasoning tokens are billed at the output price. Set thinking to the lowest level the chosen model allows (`captioning.gemini.thinking`), verify from the response's usage data that thinking tokens are near zero, and record the setting. If the model can't turn thinking down, tell me the measured thinking tokens per window before the full run.
- **Gemini cost:** prices come from config as input and output per million tokens; treat thinking tokens as output. Record prompt, output and thinking tokens separately for every call.

## Step 4 — Cache and outputs

- **Cache per window**, one JSON file each, under `data/captions/<model_tag>/W{W}_S{S}/<video_id>/<window_idx>.json`. The cache key is a hash of: video file hash, window start and end, model ID, prompt version, schema version, fps, resolution, sampling parameters, and for Gemini the media resolution and thinking setting. Store the key's inputs inside the file. If a matching file exists, skip the call. Write to a temp file and rename, so a crash never leaves a half-written file that looks complete.
- Each cache file holds: the parsed result (or null), raw response text, valid on first try (bool), retries, error (if any), prompt tokens, output tokens, thinking tokens (Gemini), latency (s), frames sent, timestamps of the frames sent, and the request settings.
- After a run, consolidate into `data/captions/<model_tag>/W{W}_S{S}/events.parquet`: one row per event, with `video_id`, `window_idx`, `window_start`, `window_end` (the whole-window interval), `phase`, `event_start`, `event_end` (the phase interval: one third of the window), all event fields, and `event_idx` within the window. Windows with zero events still appear in a separate `windows.parquet` with their `scene` text and status, so "no events" is distinguishable from "failed".
- **Duplicate check (report only, no merging):** count events within one window whose `action` text is identical or near-identical (normalised text). The 8B model repeated one event 5 times in an earlier test. Merging duplicates across overlapping windows is a later stage; don't do it here.

## Step 5 — Run log and operational numbers

Per run, write `runs/captioning/<run_id>/` with `manifest.json` (git commit, config, model IDs, prompt version, grid, fps, vLLM version from the server, package versions, video list hash) and a log file. At the end, print and save `ops_summary.csv` per model:

- windows attempted, valid on first try, valid after retry, failed
- events per window (mean, distribution), share of windows with zero events, share with any `anomaly = true`
- within-window duplicate rate
- prompt, output and (Gemini) thinking tokens per window (mean, p50, p99)
- share of events in each phase (`early`/`middle`/`late`): if almost everything is `middle`, the field carries little information
- latency per window (p50, p99) and **wall-clock seconds per hour of footage** (with concurrency)
- Gemini estimated cost per hour of footage

## Step 6 — HTML caption viewer

A static report I open in a browser to compare captions window by window: `runs/captioning/viewer/index.html` (built by a CLI command from the cached outputs; regenerating it never calls a model).

- **Plain HTML, CSS and vanilla JavaScript** in one file, no frameworks, no build step, no external CDNs. Caption data embedded as JSON in the page. Clips referenced by relative path, not embedded.
- **Video picker** (dropdown grouped by category) and a **grid picker** (8/6, 4/3) that switch the view without reloading.
- **Top of the page for the selected video:** a timeline strip with one row per model (windows coloured: anomaly flagged / events but no anomaly / no events / failed) and one row with the UCA events as bars (labelled "reference, not scored"). Clicking a window or UCA bar scrolls to that window's row.
- **One row per window:**
  - time range (`00:12–00:20`) and window index;
  - an HTML5 video player for the window. Use a **preview clip at the source frame rate** (smoother than the 2 fps model clip), generated by the viewer command and stored under `data/clips/preview/...`, and next to it a small "frames the models saw" strip of thumbnails from the model-input clip;
  - **Qwen** and **Gemini** columns side by side: the `scene` line, then each event as a compact card (`[middle] who — action — objects — where`, anomaly events highlighted in red), and status badges (retried, failed with the raw text in a collapsible block, duplicate events marked);
  - UCA sentences overlapping the window (reference only);
  - small grey footer: tokens, latency.
- **Filters:** show only windows where either model flagged an anomaly; where the models **disagree** on anomaly; where either failed or retried; that overlap a UCA event; with duplicate events.
- **Header:** run info and the per-model operational numbers from `ops_summary.csv`.
- Must stay usable for a 10-minute video with 4 s windows (about 200 rows): collapse long raw text, lazy-load videos (`preload="none"`).

## Command line

Propose final names; something like:

```bash
uv run python -m anveshan.ingest.caption --model qwen --split dev --window 8 --stride 6 [--gate none|config] [--videos ID ...] [--force]
uv run python -m anveshan.ingest.caption --model gemini --split dev --window 8 --stride 6 [--yes]
uv run python -m anveshan.ingest.caption_viewer --split dev [--videos ID ...]
```

The two models must be runnable **at the same time in separate terminals** (Qwen on the GPU, Gemini over the network) without clashing on files or the cache. Show progress (windows done/total, failures, elapsed, ETA).

## Tests (pytest; mock the model clients, never call real APIs in tests)

- Phase to time conversion (thirds of the window, including a truncated last window).
- Cache key changes when any of its inputs change, and a cache hit skips the client call.
- Validation: valid JSON passes; invalid JSON triggers exactly one retry; a second failure is recorded, not raised.
- Consolidation: events and zero-event windows end up in the right tables; failed windows are distinguishable from empty ones.
- Duplicate counting on hand-made examples.
- Clip extraction on one real short video: frame count equals `duration × fps` (within one frame) and timestamps fall inside the window.
- Viewer builds from a small fixture without errors and embeds the expected number of windows.

## First run (before the full dev run)

1. Run both models on **3 dev videos** (one with clear action, one normal video, one night or low-light if available) on the 8/6 grid.
2. Show me: effective frames per window for each model, tokens per window (including Gemini thinking tokens), latency, validity rate, the phase distribution, the projected Gemini cost for the full dev run (both grids), and 5 example windows side by side.
3. Build the viewer for those 3 videos so I can read the captions.
4. **Stop and wait for me.** I'll review the prompt and outputs before the full run. If I change the prompt, it becomes `caption_v2.md`.

## Full run (after my approval)

All dev videos, both models, both grids. Report `ops_summary.csv` for each model × grid, anything surprising, and the viewer path.

## Decision note

Draft `docs/decisions/0005-captioning-input-and-schema.md`: frames per window and fps chosen, how equal input across models was ensured, phase-instead-of-timestamps (and that it's still to be tested), why `confidence` was dropped, why windows are captioned independently, sampling parameters, Gemini media resolution and thinking setting, schema fields and the reasoning, and the measured cost and speed per hour of footage for each model. Update 0003 if the fps question is now answered.

## Done means

- `uv run pytest` passes.
- First run reviewed by me, then the full dev run complete for both models and both grids, with `ops_summary.csv` files and the viewer.
- Nothing under `serving/`, `~/serving/.venv` or `eval/` changed.
- Suggested commit messages.
