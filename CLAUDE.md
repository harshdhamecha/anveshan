# Anveshan

Anveshan is an agent that answers investigation questions over CCTV footage. It indexes videos into
timestamped structured events (YOLO + ByteTrack tracking, a vision-language model for captions,
SQLite + FAISS storage), exposes tools (search_events, get_timeline, zoom_in, track_person, cut_clip)
to an LLM agent and as an MCP server, compares the agent against a plain-RAG baseline, and benchmarks
everything on the UCA dataset. Models are served separately by vLLM in another environment and called
over an OpenAI-compatible HTTP API.

## Folder map

- `src/anveshan/config.py` — typed settings loaded from `configs/default.yaml` + `.env`
- `src/anveshan/ingest/` — decoding, tracking, windowing
- `src/anveshan/index/` — captioning, event schema, SQLite + FAISS storage
- `src/anveshan/tools/` — agent tools
- `src/anveshan/agent/` — RAG baseline + agent loop
- `src/anveshan/eval/` — question generation, harness, metrics
- `src/anveshan/mcp_server/` — MCP server exposing the tools
- `src/anveshan/api/` — FastAPI backend
- `configs/` — YAML configuration (`default.yaml`)
- `eval/` — versioned eval files (video lists, questions)
- `data/` — raw videos, annotations, cache, index (contents gitignored)
- `scripts/` — one-off and pipeline scripts
- `tests/` — pytest suite
- `docs/` — design doc, prompts, decision records
- `.claude/commands/` — project slash commands

## Commands

```bash
uv sync               # install dependencies
uv run pytest         # run tests
uv run ruff check     # lint
```

## Rules

- Never add vllm or torch-based serving code to this environment; models are reached over HTTP.
- Never modify files in `eval/` that end in `_v<number>.json`; create a new version instead.
- Every setting comes from `configs/default.yaml` or `.env`; no hard-coded paths, model names or thresholds.
- Don't download datasets or models unless asked.
