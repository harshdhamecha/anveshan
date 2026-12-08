Scaffold a new Python project called "anveshan". Scaffolding ONLY: create folders, empty modules, and config files. Do not implement any logic, download data or models, install vLLM, or run any git commands.

Context: Anveshan is an agent that answers investigation questions over CCTV footage. It indexes videos into timestamped structured events (YOLO + ByteTrack tracking, a vision-language model for captions, SQLite + FAISS storage), exposes tools (search_events, get_timeline, zoom_in, track_person, cut_clip) to an LLM agent and as an MCP server, compares the agent against a plain-RAG baseline, and benchmarks everything on the UCA dataset. Models are served separately by vLLM in another environment and called over an OpenAI-compatible HTTP API, so vLLM must NOT be a dependency here.

Requirements:
1. Use uv with Python 3.12 (`uv init --package anveshan`, src layout).
2. Folder structure:
   anveshan/
     CLAUDE.md
     .claude/commands/      # empty, add .gitkeep
     docs/design.md         # placeholder: "# Anveshan design (to be pasted)"
     docs/prompts/          # empty, add .gitkeep
     docs/decisions/        # empty, add .gitkeep
     configs/default.yaml
     src/anveshan/
       __init__.py
       config.py            # loads default.yaml + .env into a typed Pydantic settings object (stub only)
       ingest/__init__.py   # decoding, tracking, windowing
       index/__init__.py    # captioning, schema, SQLite + FAISS storage
       tools/__init__.py    # agent tools
       agent/__init__.py    # RAG baseline + agent loop
       eval/__init__.py     # question generation, harness, metrics
       mcp_server/__init__.py
       api/__init__.py      # FastAPI backend
     scripts/               # empty for now, add .gitkeep
     eval/                  # versioned eval files (video lists, questions); add .gitkeep
     data/                  # raw/, annotations/, cache/, index/ each with .gitkeep; contents gitignored
     tests/__init__.py
     README.md
     .env.example
     .gitignore
3. Each module file contains only a docstring describing its future responsibility. No functions or classes yet, except config.py, which may define the empty settings classes.
4. configs/default.yaml with placeholder keys (sensible defaults, comment each):
   - paths: raw_videos, annotations, cache, index, eval
   - models: vision {provider: gemini|vllm, name, base_url}, planner {provider, name, base_url}, embedding {name}
   - indexing: tracker_fps: 5, window_seconds: 8, window_overlap_seconds: 2, heartbeat_seconds: 30, frames_per_window, max_resolution
   - agent: max_steps: 8, max_tokens_per_question
   - eval: seed: 42, video_list: eval/videos_v1.json
   - vllm base_url default: http://localhost:8000/v1
5. .env.example with GEMINI_API_KEY= (empty). .gitignore covering .env, .venv, data/** (keeping the .gitkeep files), caches, __pycache__, *.mp4, *.avi, FAISS index files.
6. Add dependencies to pyproject.toml (declare them only, then run `uv sync` once): pydantic, pydantic-settings, pyyaml, python-dotenv, openai, google-genai, av, ultralytics, faiss-cpu, numpy, fastapi, uvicorn, mcp, tqdm. Dev group: pytest, ruff.
7. README.md: a title, a 3-line description from the context above, and a "Setup" section with the uv commands. Nothing else.
8. CLAUDE.md, under 60 lines: the project summary from the context above, the folder map with one line per folder, common commands (uv sync, uv run pytest, uv run ruff check), and these rules:
   - Never add vllm or torch-based serving code to this environment; models are reached over HTTP.
   - Never modify files in eval/ that end in _v<number>.json; create a new version instead.
   - Every setting comes from configs/default.yaml or .env; no hard-coded paths, model names or thresholds.
   - Don't download datasets or models unless asked.
9. At the end, print the final tree (excluding .venv) and the output of `uv run python -c "import anveshan"` to confirm it imports.

If anything in these instructions conflicts or fails (for example, a dependency won't resolve), stop and tell me. Don't work around it silently.