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
