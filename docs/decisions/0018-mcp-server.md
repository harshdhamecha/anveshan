# 0018: MCP server: one context per session, our own schemas, isError for every failure

- **Date:** 2026-12-23
- **Status:** Applied 2026-12-23 (`src/anveshan/mcp_server/`). Build prompt: `docs/prompts/stage5b-mcp-prompt.md`.
  See "As built" at the end for what the SDK turned out to do and the Claude Code smoke test.
- **Number:** 0017 stays reserved for the Stage 7 agent decision (named in 0016), so this is 0018.
- **Explainer:** `docs/concepts/mcp.md` (the protocol, transports, protocol versions; §8 sums up what this
  decision chose).

## Context

Stage 5a built five tools (decision 0016) behind one dispatcher, `tools.registry.call_tool`, with an `mcp`
surface that already exists (all five tools, including `cut_clip`) and an unscoped mode (`video` is an
argument). Stage 5b serves them over MCP so that Claude Code, Claude Desktop and later the web app can
investigate the footage. The tools were designed for one question about one video; an MCP host instead holds
a long conversation about any indexed video, with a planner and a system prompt we don't control.

The installed SDK is `mcp` 2.3.0. It speaks the handshake-era protocol revisions (up to `2025-11-25`) and the
stateless `2026-07-28` revision, which has no `initialize` and no session id.

## Decision

### 1. One `ToolContext` per session, unscoped

- A session gets **one** context with `video_id=None`. Handles (`E1`, `T1`) are numbered across every video in
  the session and stay valid between calls, so "zoom in on E3" works in the next message, and a cross-video
  search (no `video` given) has a context to number its results in.
- Not one context per (session, video): results of a cross-video search would have no single context to
  belong to, and the same `E1` would mean different events in different videos.
- What a session is depends on the transport:
  - **stdio:** the process. The host starts one per conversation; `session_id` is `None` there.
  - **Streamable HTTP, handshake era:** the `Mcp-Session-Id` header. The server runs **stateful**; idle
    sessions are dropped after `mcp.http.session_idle_s`, and at most `mcp.http.max_sessions` are open.
  - **Stateless HTTP** (a `2026-07-28` client): no session, so each call gets a fresh context. Handles then
    don't carry over between calls. This is accepted as a known limit, not worked around.
- Calls within one session run **one at a time** (a lock per session), because hosts may send tool calls in
  parallel and the handle tables and budget counters aren't safe under that.

### 2. Zoom budget per session: 50 calls, 1,600 frames

- Over MCP the budget doesn't need to be fair across planners (the reason in the eval). It only stops a
  runaway loop from running up costs.
- Measured cost (Stage 5a G3, Gemini LOW + people crop, `runs/tools/eval/dev/20261222-183231_eb9fd07`):
  **≈ $0.002 per zoom call**. 50 calls × 32 frames = 1,600 frames ≈ **$0.10–0.12 per session, worst case**.
- Settings in `mcp.zoom.{max_calls, frame_budget}`. The eval keeps `tools.zoom` (96 frames, 4 calls per
  question) unchanged.
- When the budget runs out, the tool returns an `isError` result saying so and that a new session resets it.

### 3. Vision role Gemini; splits from config, never an argument; no uploads

- `mcp.vision: gemini`: the Gemini caption set and Gemini zoom (the stronger pair in Stages 4–5a).
- `split` is an evaluation label (dev for tuning, test held out), not something a person should see. The
  server reads the splits listed in `mcp.splits` (`[dev, test]`); the LLM sees only video ids.
- **Uploading videos is out of scope for 5b.** It needs the whole ingest pipeline on demand (decode, track,
  gate, caption with paid Gemini calls, embed, store), minutes per video. It is a later web-app feature;
  uploaded videos would get their own label (`split = "user"`) and MCP would serve them like any other.

### 4. Every failure is an `isError` result

- **Usage and model-output errors**: rendered exactly as in the eval (`error: …` with what to do instead),
  with `isError: true`.
- **Infrastructure errors** (database, reranker, Gemini, ffmpeg): a short, actionable message plus a reference
  id, e.g. `error: search_events could not run (the search ranking service is not responding). Try again
  shortly; if it keeps failing, report ref 2d7303.` No stack traces, internal URLs or secrets in the message; the full traceback goes
  to stderr and the session trace under the same ref.
- **No silent fallback** (for example search without the reranker): results would silently get worse.
- JSON-RPC protocol errors are left to the SDK, for problems at the protocol level only.
- Truncation is not an error: it is already announced in the result text (decision 0016).

### 5. `cut_clip` returns text and a `resource_link`

- The text line (with the saved path) works in every host, and the LLM can quote it.
- A `resource_link` block (`uri`, `name`, `mimeType: video/mp4`, `size`) lets capable clients show or fetch
  the clip. Its URI is an `anveshan://clips/…` resource the server can read back, so the same link works over
  stdio and HTTP.

### 6. Resources and a prompt, in addition to tools

These cost nothing unless a person or app uses them: only tool descriptions sit in the model's context.

- `anveshan://videos`: indexed videos (id, category, duration) across `mcp.splits`.
- `anveshan://video/{video_id}/timeline`: one video's timeline, read through the session's context so its
  handles match the tools'.
- `anveshan://clips/{…}`: clips made by `cut_clip`.
- Prompt `investigate(question, video?)`: how to use the tools (search first, handles, zoom to check).
- Server `instructions`, the prompt text and resource descriptions are versioned in `docs/prompts/mcp_v1.md`,
  like `tools_v2.md`.

### 7. Low-level `Server`, with our own schemas

- `tools/list` returns `tool_schemas(s, surface="mcp", scoped=False)`, so the descriptions are byte-identical
  to the agent's `tools_v2.md` text and stay covered by the snapshot test. `tools/call` goes straight to
  `call_tool`, with the same validation, error rendering and trace as the eval.
- Rejected: `MCPServer.add_tool` with five wrapper functions. The SDK would build the schemas from Python
  signatures, which could drift from `tools_v2.md` and would duplicate every argument.
- `structuredContent` = the result model dumped to JSON. No `outputSchema` in v1, because declaring one
  obliges every result to validate against it; add it if a client needs it.
- Tool annotations: `search_events`, `get_timeline` and `list_tracks` are read-only and idempotent; `zoom_in`
  is read-only but calls a paid external model (`openWorldHint`); `cut_clip` writes a file and is not
  destructive.

### 8. Both transports

- `python -m anveshan.mcp_server --transport stdio|http`. Default stdio, for Claude Code and Claude Desktop.
- HTTP: streamable HTTP on `127.0.0.1` (port and path from config), stateful, for the web app and shared demos.
  No authentication: localhost only. The SDK's Host/Origin checks for localhost binds stay on.
- `tools/list` needs no database or model: the database connection, embedder and reranker load on the first
  call, so the host connects quickly. Logging goes to stderr only.

## Consequences

- Small tool-layer changes: `ToolContext` takes several splits and a per-context zoom budget. The eval's
  behaviour, schemas and snapshot are unchanged.
- An MCP session is a qualitative check of the tool descriptions with a stronger planner (Claude). It is not
  an eval and produces no numbers.
- Over MCP, Gemini zoom spends money with no question boundary. The per-session cap limits each session, not
  the number of sessions.

## Open items

- With the reranker down, `search_events` fails for the whole session (no fallback, §4). In the smoke test
  Claude worked around it with `get_timeline` and `zoom_in` and told the user to check the reranker; keep
  watching whether that is good enough once people other than us use it.
- Stateless (`2026-07-28`) HTTP clients lose handles between calls. Revisit if a client we care about only
  speaks that revision (fix: handles derived from the event key).
- Uploads (decision needed with the web app, Stage 9).
- Authentication, if the HTTP server ever leaves localhost.

## As built (2026-12-23)

Code: `src/anveshan/mcp_server/` (`server.py`, `sessions.py`, `errors.py`, `resources.py`, `text.py`,
`__main__.py`), text in `docs/prompts/mcp_v1.md`, settings in `mcp:` (`configs/default.yaml`), 15 tests in
`tests/test_mcp_server.py` (in-process through `mcp.Client`, plus one real stdio subprocess).

**What the SDK (mcp 2.3.0) does, found while building:**

- **No argument validation in the low-level `Server`.** It only checks `Mcp-Param` headers on stateless HTTP.
  So the model gets our `call_tool` messages (`error: bad arguments: from_s Input should be a valid number…`),
  which is what we want.
- **No `session_id` on the low-level request context.** The SDK's per-connection object (`Connection`) has
  `session_id`, a `state` dict that lasts across requests and an `exit_stack` unwound when the connection
  closes. It is reachable only as the private `ServerRequestContext.session._connection`; a test fails if the
  SDK renames it.
- **So §1's session store is the SDK's own:** a session's context lives in `connection.state` and is closed
  through `exit_stack`. A client DELETE, the SDK's idle timeout (`session_idle_timeout =
  mcp.http.session_idle_s`) and server shutdown all end the connection the same way; no eviction code of ours.
  Observed for DELETE; the other two follow from the SDK code and are not tested.
- **On the stateless revision every request gets a new `Connection`, over stdio too.** That's why stdio keeps
  one context per process instead of using `connection.state`. `mcp.Client` defaults to that revision
  (`mode="auto"` probes `server/discover`).
- **stdio points fd 1 at stderr while serving**, so a stray `print` in a handler can't corrupt the protocol;
  output before serving starts still can, so logging is set up first.
- Localhost HTTP binds get DNS-rebinding protection by default: a foreign `Host` header gets 421.

**Measured:** stdio spawn to answered `initialize` **0.51 s**, `tools/list` 2–4 ms (no database or model
touched); the first tool call adds ≈ 2 s to load bge-large, once per process.

**Smoke test (Claude Code, stdio, Harsh):** "In Vandalism036_x264, what does the shirtless man do to the
store's displays, and when?" The reranker was down, so `search_events` returned the plain infra line with
ref `816776`; the ref found the full cause in `runs/mcp/stdio/20261223-153805_c27267c/mcp.log`. Claude went on
with `get_timeline`, four `zoom_in` checks and `list_tracks`, answered, and told the user to check the reranker.
7 calls, **$0.0087**.
