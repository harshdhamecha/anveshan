# 0001: Use uv instead of conda for Python environments

- **Date:** 2026-12-08
- **Status:** Accepted

## Context

Anveshan needs two Python environments:

1. **Serving:** vLLM, which pins exact PyTorch, CUDA-library and FlashInfer versions.
2. **Application:** YOLO, ByteTrack, FAISS, FastAPI, MCP, the agent and the eval harness.

Both must be reproducible. A reviewer cloning the repo, or I on a rebuilt machine, should get the same working versions with one command.

## Decision

Use **uv** for both environments, kept separate:

- Serving env: `~/serving/.venv`, versions frozen in `serving/requirements.lock`.
- App env: the project's `pyproject.toml` + `uv.lock`, created with `uv sync`.

The app never imports vLLM; it calls the model server over an OpenAI-compatible HTTP API.

## Why

- **Reproducibility:** uv writes an exact lockfile (`uv.lock`), so `uv sync` rebuilds identical environments. Conda environment files drift unless pinned by hand.
- **Speed:** installs and re-resolves take seconds, which matters when debugging CUDA/vLLM version issues.
- **vLLM's recommended installer:** vLLM's docs recommend uv (`uv pip install vllm --torch-backend=auto`), which picks the PyTorch build that matches the installed driver.
- **Conda's main advantage no longer applies:** conda was useful for installing non-Python pieces like the CUDA toolkit. PyTorch and vLLM wheels now bundle their own CUDA runtime libraries.

## Why two environments

vLLM pins PyTorch and related packages tightly. Installing YOLO, FAISS and others alongside it risks dependency conflicts that break serving. Separating them keeps the server stable while the app changes daily.

## Consequences

- Two environments to manage; `serving/serve.sh` activates the serving one explicitly.
- Rebuilding serving: `uv venv --python 3.12 --seed && uv pip install -r serving/requirements.lock`.
- Rebuilding the app: `uv sync`.
