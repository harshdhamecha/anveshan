# Stage 5b — MCP server

## 0. How to work (read first)

- **Stop points.** Work in the order of §7, which has three stop points (**STOP 1–3**) before the final report.
  At each one, stop and wait for my go-ahead; don't start the next part. At a stop point, report:
  - what was built in that part, with file paths;
  - one raw protocol message it produces or handles (the JSON for `tools/list`, `tools/call`,
    `resources/read`, …) and what each field is for;
  - the test results;
  - the small details you decided yourself, and anything that differed from this prompt;
  - 2–3 questions to check my understanding of that part (don't answer them; I'll try first).

  Between stop points, decide small open details yourself, following the rules in this prompt.
- **Read before writing:** `docs/decisions/0018-mcp-server.md` (the decisions this prompt builds),
  `docs/concepts/mcp.md`, `tools/registry.py`, `tools/context.py`, `tools/errors.py`, `tools/schemas.py`,
  `tools/zoom.py` (budget), `tools/clip.py`, `tools/search.py` (`_check_args`), `tools/timeline.py`,
  `tools/__main__.py`, `ingest/runlog.py`, `ingest/videos.py`, `config.py`, `tests/test_tools_db.py`.
- **Read the SDK, not tutorials.** The installed `mcp` is **2.3.0**: `FastMCP` is gone
  (`mcp.server.mcpserver.MCPServer`), and the low-level `mcp.server.lowlevel.Server` takes handlers in its
  constructor (`on_list_tools`, `on_call_tool`, …). Most examples online are 1.x and will not work. Read
  `.venv/lib/python3.12/site-packages/mcp/server/lowlevel/server.py`, `mcp/server/context.py`
  (`session_id`), `mcp/client/client.py` (`Client`, which also connects to a server object in-process for
  tests) and `mcp_types/_types.py` (`Tool`, `CallToolResult`, `ResourceLink`, `ToolAnnotations`).
- **Don't assume.** If a file, field, setting or SDK name isn't where this prompt says, check and adapt.
  Record the difference in the final report; don't stop.
- **Explain as you go.** I'm learning while building. For each design choice, say in 2–3 sentences what it is
  and why, and point at the message it produces on the wire (`tools/list`, `tools/call`, `resources/read`, …).
- **Strict scope.** No agent loop, no RAG baseline, no question set, no FastAPI routes, no frontend, no
  uploads, no auth. Don't change tool behaviour for the eval: `tools_v2.md`, the schema snapshots and the
  eval's budgets stay as they are.
- **Environment.** The app uv env only. No vllm or torch serving code. Don't touch `serving/`.
- **No paid calls in this stage.** Tests use fakes. The live smoke test (§4 Part F) is mine; you only print
  the commands.
- **No downloads, no new dependencies** (`mcp` is already installed).
- **Secrets** come from `.env`. Never print or log them, and never put them in an error message. **Never
  commit**; ask at the end.
- **Don't over-engineer.** One small package, plain functions. Target about 300 lines of server code.

## 1. Goal

Serve the Stage 5a tools over MCP so that Claude Code or Claude Desktop can answer a real question about the
indexed footage, with the same schemas and dispatcher the agent uses:

> 1. Does `tools/list` return exactly the agent's schemas (plus `video`) for the five MCP tools?
> 2. Do handles and the zoom budget last for a session and stay separate between sessions?
> 3. Does every failure come back as an `isError` result a person can act on, with nothing leaked?
> 4. Does the stdio server start fast and keep stdout clean?

## 2. Already decided (decision 0018; don't reopen)

| Topic | Decision |
|---|---|
| Context lifetime | One unscoped `ToolContext` (`video_id=None`) **per session**. stdio: the process. HTTP: `Mcp-Session-Id` (stateful). Stateless HTTP: a fresh context per call (known limit) |
| Concurrency | One lock per session: calls in a session run one at a time |
| Zoom budget over MCP | Per session: `max_calls 50`, `frame_budget 1600` (≈ $0.10–0.12 worst case at G3's ≈ $0.002/call). Eval keeps 96 / 4 per question |
| Vision role | `gemini` (`mcp.vision`) |
| Splits | `mcp.splits: [dev, test]`. Never an argument; the LLM sees video ids only |
| Uploads | Out of scope |
| Errors | All failures are `isError` results. Usage/model-output: rendered as in the eval. Infra: short actionable text + `[ref xxxxxx]`, full traceback to stderr and the trace. No silent fallback |
| `cut_clip` | Text line (path) **and** a `resource_link` to `anveshan://clips/…`, readable via `resources/read` |
| Resources | `anveshan://videos`, `anveshan://video/{video_id}/timeline`, `anveshan://clips/{…}` |
| Prompt | `investigate(question, video?)` |
| Versioned text | Server `instructions`, prompt text, resource descriptions in `docs/prompts/mcp_v1.md` |
| Server class | Low-level `Server`; `tools/list` = `tool_schemas(s, surface="mcp", scoped=False)`; `tools/call` = `call_tool` |
| `structuredContent` | `result.model_dump(mode="json")`; **no** `outputSchema` in v1 |
| Annotations | search / timeline / tracks: read-only, idempotent. zoom_in: read-only, open-world (paid model). cut_clip: not read-only, not destructive |
| Transports | `python -m anveshan.mcp_server --transport stdio\|http`; HTTP on `127.0.0.1`, stateful, SDK Host/Origin checks on |
| Startup | `tools/list` needs no DB or model; DB, embedder and reranker load on the first call |
| Decision number | 0018 (0017 stays reserved for the Stage 7 agent) |

## 3. Inputs (confirm each exists)

- The tool layer: `tools_for("mcp")` gives 5 tools; `tool_schemas(s, surface="mcp", scoped=False)` gives
  OpenAI-format schemas with `video` present (`{"type": "function", "function": {name, description,
  parameters}}`). `call_tool(ctx, name, args)` returns `ToolOutput(text, result, error_kind)` and **raises**
  `InfraError` for infrastructure failures.
- `open_context(s, split=…, vision=…, video_id=None, surface="mcp", conn=…, embedder=…)`. Note: `CachedEmbedder`
  wraps the model **and** a connection; the ONNX model itself can be shared across sessions.
- Unscoped search already spans every video for the caption tag (no split filter in `search.py`). Only
  `ToolContext.video()` and `video_path()` are tied to one split.
- The zoom budget reads `s.tools.zoom.frame_budget` / `max_calls` directly (`ToolContext.frames_left`,
  `calls_left`, and the messages in `zoom.py`).
- `ClipResult` has `video_id, start_s, end_s, duration_s, path`; clips live under `paths.evidence_clips`.
- Postgres index up (`docker compose up -d`) for the DB tests; they skip when it's down, like
  `tests/test_tools_db.py`.

## 4. Work

### Part A — Tool-layer changes (small; eval behaviour unchanged)

1. **Several splits.** `ToolContext` gets an optional `splits: tuple[str, ...] | None`. When it is set,
   `video()` accepts a video whose split is in it, and `video_path()` loads the video lists of all of them.
   When it is unset, everything behaves exactly as now. The usage error for an unknown video names the
   splits ("no video 'X' in the indexed videos").
2. **Per-context zoom budget.** `ToolContext` gets optional `frame_budget` / `max_calls`; `frames_left`,
   `calls_left` and the messages in `zoom.py` use them, defaulting to `tools.zoom`. When the budget is used
   up on the `mcp` surface, the message says a new session resets it, instead of "answer from what you have".
3. `open_context` passes both through. Tests: existing tool tests and the schema snapshots pass unchanged;
   new tests for multi-split lookup and the budget override.

### Part B — Server core (`src/anveshan/mcp_server/`)

Suggested files: `server.py` (build the `Server`, handlers), `sessions.py` (session → context, locks, idle
eviction), `errors.py` (infra → message + ref), `__main__.py` (CLI). Adjust if the repo suggests better.

1. **Sessions.** A `SessionStore` maps a key to `(ToolContext, asyncio.Lock, last_used)`. Key: the
   request's `session_id`, or `"stdio"` when the transport is stdio; on stateless HTTP (no id) make a
   throwaway context per call. Each context: `surface="mcp"`, `video_id=None`, `vision=mcp.vision`,
   `splits=mcp.splits`, budget from `mcp.zoom`, its own DB connection, and a `CachedEmbedder` around the
   **shared** embedder model. Close connections on eviction and at shutdown. Evict after
   `mcp.http.session_idle_s`; cap at `mcp.http.max_sessions` (pass the SDK's own `session_idle_timeout` /
   `max_sessions` too, and say in the report which one actually fires).
2. **Lazy start.** A lifespan that loads nothing heavy. The first `tools/call` or resource read opens the
   shared embedder model. Measure the stdio startup time to a `tools/list` reply and report it.
3. **`tools/list`.** Map each OpenAI-format schema to `Tool(name, description, inputSchema=parameters,
   annotations=…)`. The text must be byte-identical to `tool_schemas(...)`. Don't add `outputSchema`.
4. **`tools/call`.** Under the session lock: `call_tool(ctx, name, args)`.
   - Success: `content=[TextContent(out.text)]`, `structuredContent=out.result.model_dump(mode="json")`,
     `isError=False`. For `cut_clip`, also add a `ResourceLink` (Part D).
   - `out.error_kind` set: `content=[TextContent(out.text)]`, `isError=True`.
   - `InfraError`: Part C.
   - Check what the low-level server does with input validation (`get_tool_input_schema`). Our
     `call_tool` already validates and renders usage errors the LLM can act on; make sure the SDK doesn't
     replace those with its own less helpful message. Report what you found.
5. **Traces.** Append each session's `ctx.trace` records as JSONL under a run folder made with
   `ingest/runlog.start_run` (`runs/mcp/<transport>/<timestamp>_<hash>/sessions/<session>.jsonl`), plus a
   `manifest.json` (config, git hash, transport). The dumps include results, so no secrets there either.
6. **Logging.** Configure logging to **stderr** before importing anything else; nothing may write to stdout
   on the stdio path (check fastembed, httpx, psycopg, the Gemini client and any progress bars).

### Part C — Errors

- `InfraError` → `isError: True` with one line: what is unavailable, in plain words, plus "try again
  shortly" and `[ref <6 hex>]`. Map the common causes to plain words (database, reranker, vision model,
  ffmpeg). The message must not contain a traceback, URL, host:port, file path or key; anything else is
  "an internal error".
- Log the full traceback at ERROR to stderr with the same ref, and record it in the trace.
- Any other unexpected exception in a handler: same treatment (`isError` + ref), never a crash of the server.

### Part D — `cut_clip` link, resources, prompt

1. **`ResourceLink`** for a clip: `uri=anveshan://clips/<relative path under paths.evidence_clips>`,
   `name="<video_id> <start>–<end> s"`, `mimeType="video/mp4"`, `size` in bytes. Reading that URI returns
   the bytes as a blob. Refuse paths outside `paths.evidence_clips` (no `..`).
2. **`anveshan://videos`**: one line per indexed video in `mcp.splits` (id, category, duration), no split
   names. Text, sorted by id.
3. **`anveshan://video/{video_id}/timeline`**: a resource template. Read it through the session's context
   (so its `E…` handles match the tools') by calling `get_timeline` for the whole video. Note that the
   20-event cap still applies and the result says so.
4. **Prompt `investigate`**: arguments `question` (required) and `video` (optional). It returns one user
   message with the question and short guidance on how to use the tools.
5. **`docs/prompts/mcp_v1.md`**: server instructions, the `investigate` text, and the resource descriptions,
   loaded the way `tools_v<N>.md` is (numbers in braces filled from config, such as the session zoom budget).
   Keep the instructions under 120 words: they sit in the host's context.

### Part E — Transports and CLI

- `uv run python -m anveshan.mcp_server [--transport stdio|http] [--port N]`, defaults from config.
- stdio: `server.run`-equivalent for the low-level `Server` (find the 2.3.0 way; the `MCPServer.run` code
  shows how it wires `run_stdio_async`).
- HTTP: streamable HTTP at `mcp.http.{host, port, path}`, stateful (not `stateless_http`), JSON or SSE
  responses as the SDK defaults. Keep the SDK's localhost Host/Origin protection on.

### Part F — Tests and the smoke-test commands

Tests (synthetic; DB tests reuse the `tests/test_tools_db.py` style and skip when Postgres is down; no live
models; use `mcp.Client(<server object>)` in-process):

- `tools/list` == `tool_schemas(s, surface="mcp", scoped=False)` (names, descriptions, schemas) with the
  annotations from §2; `video` present; no `outputSchema`
- a `search_events` call returns text + `structuredContent`, `isError` false
- handles persist across calls in one session and are independent between two sessions (two keys)
- the zoom budget is per session (fake vision client): the 51st call is an `isError` that mentions a new
  session; the eval context still gets 96 / 4
- a usage error (bad `video`, missing `query`) is `isError` with our message, not the SDK's
- an `InfraError` (DB closed, fake reranker raising) is `isError` with a ref and **no** path, URL, port or
  traceback; the server keeps answering afterwards
- calls in one session are serialised (two concurrent calls don't interleave handle numbering)
- `cut_clip` result has a `ResourceLink`; reading its URI returns the file bytes; `../` URIs are refused
- `resources/list` and the timeline template; `prompts/get investigate`
- **stdio end-to-end:** start the server as a subprocess with `Client(StdioServerParameters(...))`,
  `list_tools` succeeds (proves stdout is clean and startup works without the DB)

At STOP 3 (§7), **print** (don't run) the commands for my smoke test:

```bash
claude mcp add anveshan -- uv run --directory /home/harsh/projects/anveshan python -m anveshan.mcp_server
# then, in a new Claude Code session: /mcp, and one real question about a dev video
uv run python -m anveshan.mcp_server --transport http   # and the inspector command to look at the raw messages
```

plus a good first question for a dev video you checked has a clear answer in its Gemini captions (give the
video id and the expected time).

## 5. Config (all values in `configs/default.yaml`, typed in `config.py`)

```yaml
mcp:                              # stage 5b: MCP server (decision 0018)
  prompt_version: 1               # docs/prompts/mcp_v1.md
  vision: gemini                  # caption set + zoom model for every session
  splits: [dev, test]             # which indexed videos are served (never shown to the LLM)
  transport: stdio                # default for `python -m anveshan.mcp_server`
  zoom: {max_calls: 50, frame_budget: 1600}   # per session (≈ $0.10–0.12 worst case, G3 ≈ $0.002/call)
  http: {host: 127.0.0.1, port: 8765, path: /mcp, session_idle_s: 1800, max_sessions: 8}
```

Validate: `vision` in `models.vision`; `splits` non-empty; `frame_budget ≥ tools.zoom.max_frames`.

## 6. Outputs

- **Code:** `src/anveshan/mcp_server/` and the Part A changes in `src/anveshan/tools/`.
- **Prompts:** `docs/prompts/mcp_v1.md`.
- **Tests:** `tests/test_mcp_server.py` (+ Part A tests next to the existing tool tests).
- **Docs:**
  - `docs/decisions/0018-mcp-server.md`: set Status to applied, add anything that changed while building and
    the measured stdio startup time.
  - `docs/concepts/mcp.md`: replace §8 (open questions) with a short "What we chose" pointing to 0018; add
    what you learned about the 2.3.0 low-level API (a short code sketch of the two handlers).
  - `docs/design.md`: MCP transport answer in Phase 2's open questions; Stage 5b in the Dec 16–31 plan.

## 7. Order of work (three stop points)

1. Part A, with tests; full existing suite green.
   **STOP 1: tool-layer changes.** It touches code the eval uses, so I review it before the server is built
   on top. Show the diff of `context.py` and `zoom.py`, and confirm the schema snapshots and the existing
   tool tests are unchanged and pass.
2. Config, then Parts B and C, with tests.
   **STOP 2: the server core works in-process.** Show a `tools/list` entry next to the matching
   `tool_schemas(...)` entry (identical text), one successful `tools/call` result (content +
   `structuredContent`), one usage error and one infra error as they go over the wire, and what you found
   about the SDK's own input validation and `session_id`.
3. Part D, then Part E, then the stdio end-to-end test.
   **STOP 3: everything runs over a real transport.** Show the measured stdio startup time, a `cut_clip`
   result with its `ResourceLink`, the `resources/list` reply, and the HTTP server answering a `tools/list`
   (from an in-process `Client` pointed at the URL). Print the smoke-test commands (Part F) here, so I can
   run my Claude Code test before you write the docs.
4. Docs, including anything my smoke test turned up; `uv run pytest` and `uv run ruff check` pass.
5. **Final report:** what was built, the stdio startup time, SDK behaviours you discovered (input validation,
   session ids, idle eviction), every detail you decided yourself, the smoke-test commands and suggested
   question, and the files changed. Then ask before committing.

If this runs over, cut in this order: the timeline resource template, the `investigate` prompt, HTTP idle
eviction (keep `max_sessions`). Never cut the session store, the error mapping, the stdio end-to-end test or
the schema equality test.
