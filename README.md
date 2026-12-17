# Anveshan

Anveshan is an agent that answers investigation questions over CCTV footage.
It indexes videos into timestamped structured events (YOLO + ByteTrack, VLM captions, SQLite + FAISS) and exposes search, timeline, zoom, tracking and clipping tools to an LLM agent and as an MCP server.
The agent is compared against a plain-RAG baseline and benchmarked on the UCA dataset; models are served separately by vLLM over an OpenAI-compatible API.

## Setup

```bash
uv sync
cp .env.example .env   # then fill in GEMINI_API_KEY
uv run pytest
```

## Reproducing

Steps to rebuild every artifact from the raw data. Each step is deterministic: settings come from
`configs/default.yaml`, local paths from `.env`, and randomness from `eval.seed`.

### 1. Data

Download these and place them in the given folders. The scripts never download anything.

| What | Where |
|---|---|
| UCA annotations (`UCFCrime_Train.json`, `UCFCrime_Val.json`, `UCFCrime_Test.json`) | `data/annotations/uca/` |
| UCF-Crime videos: `Anomaly-Videos-Part-1..4/`, `Testing_Normal_Videos/` | any folder; set `UCF_CRIME_SOURCE_DIR` in `.env` to it |

### 2. Select eval videos

```bash
uv run python scripts/select_videos.py --dry-run   # print the selection only
uv run python scripts/select_videos.py
```

Selection rules (settings under `eval.selection`):

- Pool: the UCA **test** split, restricted to videos present on disk and at most 10 minutes long
  (`max_duration_seconds`, checked against the annotation `duration`).
- Per category: 7 videos chosen at random (all of them if the category has fewer). Normal: 35.
- Normal: few UCA test Normal videos exist in `Testing_Normal_Videos`, so Normal annotations are also
  taken from UCA **val**. If that still falls short of 35, the rest come from on-disk Normal videos
  annotated in UCA **train** (`normal_fallback_annotations`). Those always go to test.
- Split: Normal has 8 dev videos, all with test/val annotations (`dev_normal`). Other categories
  have 2 dev videos when more than 5 are selected, otherwise 1. The rest go to test.

Outputs (versioned by `eval.video_list`; the script refuses to overwrite an existing version):

- `eval/videos_v1.json`: the video list (path, category, split)
- `data/annotations/uca/{dev,test}_v1.json`: UCA-format annotations of the selected videos
- `data/raw/ucf-crime/{dev,test}/<category>/<video>.mp4`: copies of the videos

v1 has 122 videos: 32 dev and 90 test, 3.9 hours in total (35 Normal, 20 of them from train
annotations; Abuse and Fighting have only 5 videos each under the cap).

### 3. Stage 1: perception, windows and gate

Needs the YOLO weights in `data/models/` (`yolo11m.pt`) and a free GPU (stop vLLM first).

```bash
uv run python -m anveshan.ingest.perceive --split dev          # per-frame motion, detections, tracks (cached)
uv run python -m anveshan.ingest.windows  --split dev          # windows_W8_S6.parquet from stored tables
uv run python -m anveshan.ingest.gate     --split dev --all-modes   # kept/total per gate mode (descriptive)
uv run python -m anveshan.ingest.debug_video --split dev --videos Stealing091_x264   # boxes + tracks + motion
```

Outputs go to `data/perception/<model>/<split>/<video_id>/` (e.g. `yolo11m`; pick another with `--model yolo11l.pt`
on any of the four commands) and logs to `runs/perception/{perceive,windows}/…` and `runs/gate/apply/…`, one folder
per model, grid and split, ending in `<timestamp>_<git hash>/` (`docs/layout-migration.md`). Settings are under
`perception`, `windows` and `gate` in `configs/default.yaml`; see `docs/decisions/0005`.

### 4. Stage 2: window captions

Needs vLLM serving Qwen (`serving/serve.sh vl8b`) and `GEMINI_API_KEY` in `.env`.

```bash
uv run python -m anveshan.caption --model qwen   --split dev        # captions every 8/6 window (cached per window)
uv run python -m anveshan.caption --model gemini --split dev        # cost guard: asks for --yes above $2
uv run python -m anveshan.caption.viewer --split dev                # runs/captions/viewer/dev/index.html
```

Both models read the same 2 fps clips (`data/clips/model/`). Captions are cached per window in
`data/captions/<model>/W8_S6/<split>/<video_id>/`. Consolidated `events.parquet` and `windows.parquet`
(one per split) go in `data/captions/<model>/W8_S6/<split>/`. Logs and `ops_summary.csv` go to
`runs/captions/models/<model>/W8_S6/<split>/<timestamp>_<git hash>/`.

- **Other grids:** `--window 4 --stride 3`.
- **Gating:** `--gate config` applies the `gate:` block; the default `none` captions every window.
- **Re-captioning:** `--force` ignores the cache, which is needed after a vLLM server change.
- **Test split:** refused unless `--allow-test` is given.

Settings are under `captioning` in `configs/default.yaml`; see `docs/decisions/0007`.
