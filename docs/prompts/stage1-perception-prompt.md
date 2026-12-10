# Anveshan — Stage 1: Perception and window selection

## Who you're working with and how to work

I'm building Anveshan, an agent that answers investigation questions over CCTV footage. This task builds **only the first stage of the indexing pipeline**: from raw video to a table of time windows, each with cheap signals (motion, detected objects, tracks), plus the gate that decides which windows are worth sending to a vision model later.

Ground rules:

1. **Start in plan mode.** Explore the repo first (read `CLAUDE.md`, `configs/default.yaml`, the settings code, `eval/videos_v1.json`, `src/anveshan/`, `docs/decisions/`). Then present a plan: files you'll create or change, new dependencies, the config keys you'll add, and anything that doesn't match what this prompt describes. **Wait for my approval before writing code.**
2. **Don't make assumptions. Ask me whenever something is unclear or the repo doesn't match this prompt**: an unexpected file format, a missing path, a conflicting config structure, a dependency that won't install, a design choice this prompt doesn't settle. A short question is always better than a confident guess. List open questions together rather than one at a time when you can.
3. **Explain your reasoning as you go.** I want to learn from this, not just receive code. When you make a non-obvious choice, say why in one or two sentences, and leave short comments in the code explaining *why*, not *what*.
4. **Verify, don't assume.** When behaviour depends on a library version (Ultralytics tracker settings, PyAV seeking, PyTorch CUDA support), read the installed source or run a small check before relying on it, and tell me what you found.
5. **Stay in scope.** Do not build anything for captioning, indexing, search, the agent, or evaluation against ground truth. No vision-language model calls, no SQLite/FAISS, no metrics against UCA annotations. If something seems to need them, stop and ask.
6. **Don't commit without asking.** Suggest a commit message at each milestone; I'll decide.

## Environment (important)

- **Do not use or modify the serving environment** (`~/serving/.venv`, the `serving/` folder, `serving/serve.sh`, `serving/requirements.lock`). vLLM lives there and must stay untouched.
- **Create a new uv environment for the app at the repo root** (`pyproject.toml` + `uv.lock` + `.venv/`), managed only with `uv`. If a root `.venv` or app-level `pyproject.toml` already exists, show me what's in it and ask before changing anything.
- **GPU:** RTX 5070 Ti, Blackwell architecture (compute capability sm_120), 16 GB, Ubuntu 24.04, NVIDIA driver 580 (open). The system `nvcc` is CUDA 13.5 and a CUDA 13.2 toolkit also exists at `/usr/local/cuda-13.2`; this stage shouldn't need either, because PyTorch wheels ship their own CUDA runtime.
  - Install PyTorch **before** Ultralytics, from the official PyTorch wheel index, with a CUDA build that supports sm_120. Pin it through `[tool.uv.sources]` / an explicit index in `pyproject.toml` so Ultralytics can't pull in a different torch.
  - Verify after installing: `torch.cuda.is_available()` is True, `torch.cuda.get_arch_list()` includes `sm_120`, and a small matmul on the GPU runs. Show me the output. If no wheel works, stop and ask; don't fall back to CPU silently.
- **vLLM must not be running** while you test detection (it reserves about 92% of GPU memory). Before any GPU work, check `nvidia-smi`; if a vLLM process is there, tell me and wait.
- Don't install system packages (apt) without asking. If PyAV needs FFmpeg libraries that are missing, tell me.

## Inputs

- **Video list:** `eval/videos_v1.json` (immutable; never edit it). Read its structure and tell me what you see before writing the loader. It should identify each video, its category, and its split (dev or test). This stage runs on **dev videos by default** (about 32). Test videos only run with an explicit `--split test` flag, and I'll do that later.
- **Video files:** UCF-Crime videos (mostly 320×240, about 30 fps, MP4 named like `Robbery048_x264.mp4`), somewhere under the gitignored `data/` folder. Find the actual location from the config or the folder structure; if it's ambiguous, ask.
- All paths come from config (Pydantic settings + YAML + `.env`, as the repo already does). Nothing hard-coded.

## What to build

Place code in `src/anveshan/ingest/` (create submodules as needed, e.g. `decode.py`, `motion.py`, `detect.py`, `windows.py`, `gate.py`, `cli.py`). Shared data models go wherever the repo keeps schemas; if there's no such place, propose one.

### Key design principle: store per-frame signals, derive windows later

The window grid (length and stride), which object classes trigger the gate, and the gate thresholds are **not decided yet**. So the expensive pass stores **raw per-frame signals**, and windows are computed from those stored tables by a separate, fast step. Changing the grid or the gate must never require decoding or running the detector again.

### Step 1 — Decode and sample frames

- Use **PyAV** to decode.
- Sample at `perception.sample_fps` (default **5**). For each target time `k / sample_fps`, take the decoded frame whose presentation timestamp is closest. **Use the frame's real timestamp (from PTS and the stream time base) as `t`**, not `index / fps`, because some videos have variable or slightly wrong frame rates.
- Record per video: container fps, stream duration, number of decoded frames, number of sampled frames, resolution, and any decode errors (log them and continue; never crash the whole run on one bad video).
- Don't load whole videos into memory; process frames as a stream.

### Step 2 — Motion signals (two methods, both stored)

Compute on grayscale versions of the sampled frames, after a small Gaussian blur to suppress compression noise:

1. **Frame differencing:** absolute difference between the current and previous sampled frame. Store `diff_mean` (mean absolute difference over unmasked pixels) and `diff_frac` (fraction of unmasked pixels whose difference exceeds `perception.motion.diff_pixel_threshold`, default 25 on a 0–255 scale).
2. **Background subtraction (OpenCV MOG2):** learns what the static scene looks like and marks pixels that differ. Store `mog2_frac` (fraction of unmasked pixels marked foreground after a small morphological opening to remove speckle). Ignore MOG2's shadow label (treat shadows as background). The first few seconds are unreliable while the model learns the scene: store a boolean `mog2_warmup` for frames within `perception.motion.mog2_warmup_s` (default 2 s) of the start.

**On-screen timestamp mask.** Many CCTV videos burn a clock into the image; its digits change every second, which looks like motion. Build a per-video mask of overlay pixels and exclude them from all motion signals:

- Propose a simple, explainable heuristic before implementing it (e.g. pixels that change in a large fraction of 1-second steps but whose neighbourhood is otherwise static, restricted to the edge bands of the frame). Explain it to me in plain words.
- Save the mask as a PNG next to the video's outputs (mask in red over a sample frame) so I can check it by eye.
- Support a manual override in config (rectangles to mask, per video or global).
- Many videos have no overlay; the mask must be allowed to be empty.

### Step 3 — Detection and tracking

- **Ultralytics YOLO11** with its built-in **ByteTrack** tracker. Model size in config (`perception.detector.model`, default `yolo11m.pt`; tell me the measured speed so we can decide whether to change it).
- Run on **every sampled frame** (not only frames with motion). Reason: ByteTrack needs consecutive frames to keep track IDs stable, and YOLO at 5 fps on 320×240 is cheap compared with the vision-model stage later. Measure the throughput so this decision is backed by a number.
- Detect **all COCO classes**, with a low storage threshold (`perception.detector.store_conf`, default 0.25). Gates apply their own, stricter thresholds later. Don't filter classes at this stage; deciding which classes matter is a later choice.
- **Tracker settings at 5 fps:** ByteTrack's defaults assume 30 fps. In particular, how long a lost track is kept (`track_buffer`) and how Ultralytics scales it by frame rate. **Read the installed Ultralytics source** to find out exactly how `track_buffer` and `frame_rate` interact, explain it to me, and set it so a lost track survives about `perception.tracker.lost_track_s` seconds (default 2 s). Use a custom tracker YAML stored in the repo, not an edited package file.
- **Reset the tracker between videos** so track IDs never carry over. Verify this with a check (two videos in a row; IDs restart and don't collide).
- Track IDs are per video only.

### Step 4 — Per-video outputs

Write to `data/perception/<video_id>/` (path from config):

- `frames.parquet` — one row per sampled frame: `frame_idx`, `t` (seconds, float), `diff_mean`, `diff_frac`, `mog2_frac`, `mog2_warmup`, `n_detections`.
- `detections.parquet` — one row per detection: `frame_idx`, `t`, `track_id` (nullable: untracked detections have none), `class_id`, `class_name`, `conf`, `x1, y1, x2, y2` (pixels).
- `tracks.parquet` — one row per track: `track_id`, `class_name` (majority class), `first_t`, `last_t`, `n_frames`, `mean_conf`.
- `meta.json` — video id, category, split, source path, resolution, container fps, duration, frames decoded and sampled, decode errors, whether an overlay mask was found, timings per step (decode, motion, detection) in seconds, and **reproducibility info**: config hash for this stage, git commit, package versions (torch, ultralytics, opencv, av), model file name.
- `overlay_mask.png` — for checking the mask by eye.

**Caching:** if `meta.json` exists with the same stage config hash, skip the video. `--force` recomputes. A crash mid-run must leave no half-written files that look complete (write to a temp name, then rename).

### Step 5 — Windows (fast, derived step)

A function that reads a video's `frames.parquet`, `detections.parquet` and `tracks.parquet` and builds windows for a given grid, plus a CLI that writes `data/perception/<video_id>/windows_W{W}_S{S}.parquet`.

**Grid definition** (make these exact, and unit-test them):

- Window *i* starts at `i × S` and ends at `min(i × S + W, duration)`. Generate windows while the start is earlier than the duration.
- Drop a final window shorter than `windows.min_window_s` (default 2 s), unless it's the video's only window.
- Defaults: `W = 8`, `S = 6`, both in config and overridable from the CLI.
- **Why the overlap:** with length W and stride S, any event lasting at most W − S seconds falls entirely inside at least one window. Put this in a code comment.

**Columns per window:**

- `video_id`, `window_idx`, `start`, `end`, `n_frames` (sampled frames inside)
- Motion: for each of `diff_frac`, `diff_mean`, `mog2_frac` — the max, mean and 90th percentile over the window's frames (exclude MOG2 warm-up frames from MOG2 statistics; if all are warm-up, leave them null)
- Objects: for each COCO class seen anywhere in the video, two columns — the maximum number of that class in any single frame, and the number of frames containing it. Use the gate's confidence threshold `gate.detector.min_conf` (default 0.4) when counting, not the storage threshold. To avoid hundreds of columns, it's fine to store these as a map/struct column instead; propose the format.
- `track_ids` (list) and `n_tracks` — tracks present in the window
- `is_heartbeat` — see below

**Heartbeat:** some events have no person or vehicle in view (fires, explosions), so the gate must still sample the scene regularly. For each `k = 0, 1, 2, …` with `k × H < duration` (`H = gate.heartbeat_s`, default 30), mark the window whose start is closest to `k × H` as a heartbeat window (ties → earlier window).

### Step 6 — The gate

A **pure function** `select_windows(windows_df, gate_config) -> DataFrame` that returns the windows with two added columns: `keep` (bool) and `keep_reason` (e.g. `motion`, `detector`, `heartbeat`, `all`). No side effects, so it's trivial to test and can be re-run with different settings in milliseconds.

Gate modes (`gate.mode`):

- `none` — keep every window (`keep_reason = all`). This is the reference, and also the right choice for short incident clips.
- `motion` — keep if the chosen motion statistic exceeds a threshold (`gate.motion.signal`: one of the window motion columns, default `diff_frac_p90`; `gate.motion.threshold`).
- `detector` — keep if any class in `gate.detector.classes` (default: person, bicycle, car, motorcycle, bus, truck) appears in at least `gate.detector.min_frames` frames of the window (default 2) at `gate.detector.min_conf`.
- `motion_and_detector` — keep only if both conditions hold. This mirrors the product cascade: cheap motion check first, objects second.

`gate.heartbeat` (bool, default true) adds heartbeat windows to any mode except `none`.

Also add a CLI that applies a gate to a split and prints, per video and overall: total windows, kept windows, share kept, and the count by `keep_reason`. **This is a descriptive summary only, with no comparison to ground truth.**

## Configuration

Add `perception:`, `windows:` and `gate:` sections to `configs/default.yaml`, loaded through the repo's existing Pydantic settings (with validation: e.g. stride must be > 0 and ≤ window length; thresholds in valid ranges). Propose the exact YAML in your plan before writing it. If the existing settings structure makes this awkward, ask rather than restructuring it.

## Command-line entry points

Propose final names; something like:

```bash
uv run python -m anveshan.ingest.perceive --split dev [--videos ID ...] [--force]
uv run python -m anveshan.ingest.windows  --split dev [--window 8 --stride 6]
uv run python -m anveshan.ingest.gate     --split dev [--mode detector ...]
```

Show progress (videos done, current video, elapsed time), and log to a file under the run's output folder as well as the console.

## Tests

Use pytest. At minimum:

- **Grid:** normal video; duration shorter than W; duration exactly a multiple of S; short final window dropped; single-window video kept.
- **Heartbeat:** correct windows chosen, including ties.
- **Window aggregation:** on a small synthetic `frames`/`detections` table where you know the right answers (max, mean, percentiles, per-class counts, confidence threshold applied, MOG2 warm-up excluded).
- **Gate:** each mode on a synthetic windows table; heartbeat added correctly; `none` keeps everything; the function doesn't modify its input.
- **Tracker reset:** two videos in a row don't share track IDs.
- **Integration:** run the whole stage on one real short dev video, then check the output files exist, have the expected columns, and timestamps are increasing and within the duration.

## Checks to run and report back to me

1. The environment check output (torch, CUDA, sm_120, GPU matmul).
2. What `eval/videos_v1.json` looks like and how many dev videos were found on disk (and any missing files).
3. Your explanation of Ultralytics' `track_buffer` / `frame_rate` behaviour and the values you chose.
4. Results on all dev videos: a table per video (duration, frames sampled, decode errors, detections per frame, number of tracks, overlay mask found yes/no, time per step), and overall **throughput for each step in seconds of video processed per second of wall time**.
5. **Visual checks** I can open myself:
   - overlay mask PNGs for 5 videos (include at least two with a visible clock if any exist);
   - for 3 videos, a short debug video with boxes, class names, track IDs and the motion scores drawn on each frame, so I can judge tracking and motion quality by eye.
6. Window and gate summaries for the 8/6 grid: windows per video, and the share kept by each gate mode with default settings.
7. Anything that surprised you or that you think is wrong with this design.

## Decision note

Draft `docs/decisions/0004-detector-and-tracker.md` (follow the format of the existing notes): Ultralytics YOLO11 + built-in ByteTrack, chosen for speed of building; **licence: AGPL-3.0**, which is fine for a public portfolio repo but would require open-sourcing the whole service or buying a commercial licence if Anveshan were sold as a hosted product; the alternative considered (RT-DETRv2/D-FINE via Hugging Face transformers with `supervision` ByteTrack, Apache-2.0/MIT) and when to switch. Also record the decision to run the detector on every sampled frame and the measured throughput that justifies it.

## Done means

- `uv run pytest` passes.
- All dev videos processed, with outputs, logs, and the reports above.
- No changes to anything under `serving/`, `~/serving/.venv`, or `eval/`.
- A suggested commit message (don't commit until I say so).
