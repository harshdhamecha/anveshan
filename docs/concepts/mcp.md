# MCP: serving the tools to any client

The Model Context Protocol (MCP) is a standard way for an LLM application to find and call tools that live in
another process. Stage 5a built five tools that our own agent calls in-process. Stage 5b puts the same tools
behind MCP so that Claude Code, Claude Desktop, or any other MCP client can investigate the footage, and so
can the web app later. This doc explains the protocol with our own tools as the examples, and ends with the
design questions Stage 5b has to settle.

- Tools it serves: `src/anveshan/tools/` (`registry.py`: `tools_for("mcp")`, `call_tool`, `tool_schemas`)
- Server (Stage 5b): `src/anveshan/mcp_server/server.py`
- SDK: `mcp` 2.3.0 (the official Python SDK). The high-level class is `mcp.server.mcpserver.MCPServer`; in
  1.x it was called `FastMCP`, and most tutorials online still use the old name (see §9).
- Related: `docs/concepts/tool-design-for-llms.md` (schemas are prompts), decision 0016

## 1. The problem MCP solves

Without a standard, every pairing of an LLM app with a tool set needs its own glue code. Our agent loop
(Stage 7b) will be one such piece of glue: it turns our tools into OpenAI-style `tools` JSON, sends them to
the planner, reads `tool_calls` back, and runs `call_tool`. Claude Desktop would need different glue, and so
would Cursor or the web app.

MCP divides the job into three roles:

| Role | What it is | In our case |
|---|---|---|
| **Host** | The app the person uses. It owns the LLM and the chat. | Claude Code, Claude Desktop |
| **Client** | A connector inside the host: one per server. It speaks the protocol. | Built into the host; we don't write it |
| **Server** | A program that offers tools (and maybe data). | `anveshan.mcp_server`, wrapping `call_tool` |

The host's LLM is the planner. It is the same loop as Stage 7b: list the tools, let the model pick one, run
it, give the result back, repeat. The difference is that **someone else writes the loop**. We control only
what the server says: the tool names, descriptions, schemas, and results. Over MCP, the tool descriptions are
the only prompt we get, because we don't write the system prompt (`docs/prompts/agent_v1.md` is not involved).

## 2. On the wire: JSON-RPC messages

MCP messages are JSON-RPC 2.0: each request has an `id`, a `method` and `params`; each response has the same
`id` and either a `result` or an `error`. A session has three phases.

**1. Handshake (`initialize`).** The client sends its protocol version and capabilities; the server replies
with its own version and what it offers (`tools`, `resources`, …). The two settle on one protocol version.
(The newest protocol revision drops this step, see §5.)

**2. Discovery (`tools/list`).** The client asks what tools exist. This is the reply our server will send for
`search_events` (real schema from `tool_schemas(s, surface="mcp", scoped=False)`, descriptions shortened):

```json
{"jsonrpc": "2.0", "id": 2, "result": {"tools": [{
  "name": "search_events",
  "description": "Find captioned events in the video by meaning, best match first. The captions were written automatically for overlapping 8 s windows …",
  "inputSchema": {"type": "object", "required": ["query"], "properties": {
    "query":  {"type": "string",  "description": "What to look for, in plain words, e.g. \"a man takes a bag from the cou…"},
    "after":  {"type": "number",  "description": "Only events whose window ends after this time, in seconds …"},
    "before": {"type": "number",  "description": "Only events whose window starts before this time, …"},
    "k":      {"type": "integer", "description": "How many results to return (default 5, at most 10)."},
    "video":  {"type": "string",  "description": "The video id, e.g. Abuse037_x264."}}}
}, …]}}
```

It is the same JSON Schema we already give Gemini and vLLM. The only difference is the field name
(`inputSchema`, where OpenAI uses `parameters`). `video` is present because MCP is unscoped: the server
doesn't know which video the person is asking about.

**3. Calls (`tools/call`).** The host's LLM chose a tool, so the client sends:

```json
{"jsonrpc": "2.0", "id": 7, "method": "tools/call",
 "params": {"name": "search_events", "arguments": {"query": "a dog in the snow", "video": "Abuse037_x264"}}}
```

and the server replies with a `CallToolResult`:

```json
{"jsonrpc": "2.0", "id": 7, "result": {
  "content": [{"type": "text", "text": "search \"a dog in the snow\" in Abuse037_x264: 2 results, best first\nE1  42.0–50.0 s (middle)  a dark-colored dog walks …"}],
  "structuredContent": {"query": "a dog in the snow", "events": [ … ]},
  "isError": false}}
```

The three fields correspond to what `call_tool` already returns:

| `CallToolResult` field | What reads it | Our `ToolOutput` |
|---|---|---|
| `content` (a list of blocks: text, image, audio, resource link) | The LLM | `.text` (the `render()` lines) |
| `structuredContent` (JSON, optionally checked against an `outputSchema`) | Programs: UIs, scripts | `.result` (the Pydantic model, dumped) |
| `isError` | The LLM, as "this call failed, try something else" | `error_kind` is `usage` or `model_output` |

In Stage 5a we kept the text the LLM reads apart from the typed result, which pays off here: MCP has a field
for each.

### Two kinds of failure

- **A tool error** is a normal result with `isError: true`. The LLM reads it and can recover, for example
  `error: zoom span 40.0 s is longer than 16.0 s; split it`. This is the `ToolError` path in our registry.
- **A protocol error** is a JSON-RPC `error` (an unknown method, malformed JSON, or a crash in the server). The
  host usually shows it to the person instead of the model.

Our `InfraError` (the database is down, or the reranker server isn't running) is never shown to the planner
in the eval, because the eval needs to tell "the model failed" apart from "our infrastructure failed". Over
MCP, a person is reading. A short `isError` result such as "the reranker at :8002 is not reachable" is more
useful to them than a stack trace. That choice is one of the §8 questions.

## 3. Three primitives: tools, resources, prompts

MCP servers can offer three kinds of things. They differ in **who decides to use them**:

| Primitive | Who chooses it | Example | Anveshan candidate |
|---|---|---|---|
| **Tool** | The model, mid-conversation | `tools/call search_events` | All five tools |
| **Resource** | The app or the person (read-only data, addressed by URI) | `resources/read anveshan://video/Abuse037_x264/timeline` | A video's full timeline; the list of videos; an exported clip |
| **Prompt** | The person (a ready-made template, often shown as a slash command) | "Investigate this video" | A prompt that explains the tools and the handles, like a small `agent_v1.md` |

A rule of thumb: if the model should decide when it's needed, make it a tool. If it's context a person attaches
or an app shows, make it a resource. `cut_clip` sits between the two. The *call* is a tool (the model decides a
clip is worth making), but the *clip* is data: its result can carry a `resource_link` content block pointing at
the file instead of a bare path. Hosts differ a lot in how much of resources and prompts they support (Claude
Code and Desktop mainly use tools), so **tools are the part that has to work**. Resources are optional extras.

## 4. Transports: how the bytes move

The JSON-RPC messages are the same whichever transport carries them.

### stdio

The host starts the server **as a subprocess** (for example `uv run python -m anveshan.mcp_server`) and the
two exchange newline-delimited JSON over the subprocess's stdin and stdout.

- **stdout belongs to the protocol.** A single stray `print()`, a library that logs to stdout, or a progress
  bar on stdout puts non-JSON on the wire, and the host reports a broken connection or drops the server.
  All logging must go to **stderr** (hosts usually save stderr to a log file you can read).
- **One process per host session.** Claude Code starts the server when the session begins and kills it when
  the session ends. In-process state (open database connections, the loaded embedder, the `E1` handle table)
  lasts exactly that long, and only one person is using it.
- **Startup time is visible.** Our server loads fastembed's bge-large ONNX model in-process, and the host waits
  for that before it can list tools. If it's slow, load it lazily on the first search, or in a lifespan hook
  that runs while the handshake happens.
- **No network, no authentication.** Access comes from being able to run the command.

### Streamable HTTP

The server is a long-running web service with a single endpoint (by default `/mcp`). The client POSTs each
JSON-RPC message. The server can reply with plain JSON, or open a Server-Sent Events (SSE) stream on that
response to send progress notifications before the final result.

- **Many clients, one process.** The web app, a second Claude Desktop, and a test script can all connect.
  Per-person state has to be tied to something: in the older protocol versions, an `Mcp-Session-Id` header
  that the server issues at `initialize`.
- **It's a network service.** Bind it to `127.0.0.1` unless you mean to expose it. Browsers can be tricked
  into sending requests to localhost (DNS rebinding), so the SDK turns on Host/Origin checking automatically
  for localhost binds (`transport_security` in `MCPServer.run`). Anything beyond localhost needs real
  authentication (MCP specifies OAuth for that), which is out of scope for us.
- The SDK runs it with `server.run("streamable-http", host=..., port=..., streamable_http_path="/mcp")`, or
  you can mount `server.streamable_http_app()` inside another ASGI app, for example next to our FastAPI routes.

The older "HTTP+SSE" transport (two endpoints) is deprecated. The SDK still has `run("sse")` for old clients,
but we won't use it.

| | stdio | Streamable HTTP |
|---|---|---|
| Who starts the server | The host, per session | You, once |
| Clients per process | 1 | Many |
| State lives in | The process | Something keyed per request or session (§5) |
| Security | Being able to run the command | Bind address, Origin checks, auth |
| Logging | stderr only | Anywhere |
| Our use | Claude Code / Desktop smoke test | The web app, shared demo |

## 5. Protocol versions, and why state is the hard part

Protocol versions are dates. SDK 2.3.0 supports two eras (`mcp_types/version.py`):

- **Handshake era** (`2024-11-05` … `2025-11-25`): `initialize` first, then a session. Over HTTP, the session
  is tracked by the `Mcp-Session-Id` header.
- **Modern** (`2026-07-28`): **stateless**. Each request is a self-contained POST with no `initialize` and no
  session id. The protocol version and client info come with every request, and an optional
  `server/discover` call replaces the handshake for finding out what the server offers.

The SDK handles both, so the server code is the same. The difference that matters for our design: **the
protocol no longer guarantees that two calls belong to one conversation.** Over stdio, one process is still
one host session, so in practice the process stays tied to that conversation. Over HTTP with a modern client,
consecutive calls can come from different people.

This matters because our tools have per-question state in `ToolContext`:

- **Handles.** `E1`, `T1` are numbered per question so that the LLM can refer back to them ("zoom in on E3").
  If each MCP call gets a fresh context, `E1` in one result and `E1` in the next can be different events.
- **Budgets.** `zoom.frame_budget: 96` and `max_calls: 4` apply *per question* and protect against a looping
  planner running up Gemini costs. Over MCP there is no "question" that we can see, only a stream of calls.

Possible answers (to decide in 5b): one context per stdio process (handles last the whole session; budgets
become per-session, which needs a reset or a higher cap); handles that don't depend on state (derived from the
event key, like `Abuse037_x264@42.0`); or budgets enforced per call and per time window instead of per
question.

## 6. How hosts find a server

A host learns about a server from configuration, then calls `initialize` + `tools/list` itself.

**Claude Code**: register the server with the CLI:

```bash
claude mcp add anveshan -- uv run --directory /home/harsh/projects/anveshan python -m anveshan.mcp_server
claude mcp add --transport http anveshan-http http://127.0.0.1:8765/mcp
claude mcp list            # shows each server and whether it connected
```

`--scope project` writes a shared `.mcp.json` in the repo instead of your user settings. Inside a session,
`/mcp` shows the servers, their status, and their tools. Tools appear to the model as `mcp__anveshan__search_events`.

**Claude Desktop**: add an entry under `mcpServers` in `claude_desktop_config.json` (`command`, `args`, `env`)
and restart the app.

A few things follow from how hosts use the tool list:

- **The tool list sits in the model's context on every turn.** Each description is paid for in tokens on every
  message, and it competes with the person's own tools. That's why `tools_v2.md` matters even more here than
  in the eval. (Some hosts load tool schemas only when needed if there are many, but don't count on it.)
- **The host may ask the person before each call.** Claude Code asks permission for MCP tools unless they are
  allowed. *Tool annotations* (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`) let the
  server describe a tool's behavior. The host can use them for display or permission rules, but they are
  hints and not a security boundary. For us: `search_events`, `get_timeline` and `list_tracks` are read-only;
  `zoom_in` is read-only but **costs money** (it calls Gemini); `cut_clip` writes a file.
- **Hosts set timeouts.** A `zoom_in` that decodes 32 frames and waits for Gemini can take several seconds. MCP
  has progress notifications, and the `Context` object the SDK passes to a tool can send them
  (`await ctx.report_progress(...)`).
- **The tool list can change.** A server can send `notifications/tools/list_changed`. We don't need this.

## 7. What changes from our own agent loop

| | Our agent (Stage 7) | MCP host |
|---|---|---|
| Planner | Gemini / Qwen, which we choose | Whatever the host runs (Claude) |
| System prompt | `agent_v1.md`, versioned | Not ours; descriptions are all we control |
| Scope | One video, fixed per question | Unscoped: `video` argument, any video of the split |
| Tool set | 4 (no `cut_clip`) | 5 |
| Answer format | Structured JSON, scored | Free text to a person |
| Budgets | Per question | Per ? (§5) |
| Infra failures | Hidden, raised, run marked bad | Shown to the person |
| Trace | JSONL per question for the eval | Optional; useful for the demo and debugging |

Because the planner is a different and stronger model with no system prompt from us, an MCP session is a good
**qualitative** check of the tool descriptions: if Claude misuses a tool, the description is probably unclear.
It is not an eval, and it doesn't produce numbers.

## 8. Design questions for Stage 5b

1. **Context lifetime:** one `ToolContext` per stdio process, per call, or per (session, video)? This decides
   whether handles survive between calls (§5).
2. **Budgets over MCP:** keep `frame_budget` / `max_calls` (per what?), raise them, or add an MCP-specific
   setting in `configs/default.yaml`? `zoom_in` is the only tool that costs money.
3. **Vision role and split:** which caption set and zoom model does MCP use (`gemini` or `qwen`), and which split
   (dev, test, or either as an argument)? Both come from config.
4. **Infra errors:** an `isError` result with a short message for the person, or a protocol error?
5. **`cut_clip` output:** a file path in text, a `resource_link` block, or a URL served over HTTP?
6. **Resources and prompts:** add a video list resource and an "investigate" prompt, or stay with tools only?
7. **Wrapping:** register each tool with `MCPServer.add_tool` using a thin wrapper per tool (the SDK builds the
   schema from the Python signature, which could drift from `tools_v2.md`), or use the low-level `Server` and
   return our own `tool_schemas(...)` from `tools/list` so the schema stays byte-identical to the agent's?
8. **Transports:** stdio for Claude Code/Desktop plus streamable HTTP on localhost for the web app, picked with a
   flag (`--transport stdio|http`), with the host and port in config.

## 9. Pitfalls checklist

- No `print()` anywhere on the stdio path. Configure logging to stderr before importing anything noisy.
- `from mcp.server.fastmcp import FastMCP` (v1 tutorials) raises `ModuleNotFoundError` in mcp 2.x. Use
  `from mcp.server.mcpserver import MCPServer`. Migration guide:
  https://py.sdk.modelcontextprotocol.io/v2/migration/
- The host starts the server with *its* working directory and environment. Use `uv run --directory …`, and
  check that `.env` (Gemini key, `POSTGRES_PASSWORD`) is found from that directory.
- Restart the host (or reconnect with `/mcp`) after changing tool descriptions, because hosts cache `tools/list`.
- Test without a host first: `mcp.Client(server)` given the server object itself connects in-process, so a
  pytest can call `list_tools` / `call_tool` with no subprocess (the same class takes a URL or
  `StdioServerParameters` for the real transports). Also, `npx @modelcontextprotocol/inspector` gives a UI that shows the raw messages.

## Further reading

- Spec and concepts: https://modelcontextprotocol.io (architecture, transports, tools, resources)
- Python SDK: https://github.com/modelcontextprotocol/python-sdk
