"""The MCP server: the Stage 5a tools over the low-level SDK `Server` (Stage 5b, decision 0018).

    server = build_server(settings, mode="process")      # stdio: one session per process
    server = build_server(settings, mode="connection")   # HTTP: one session per MCP session id

Why the low-level `Server` and not `MCPServer` (decision 0018 §7): `tools/list` returns our own
`tool_schemas(s, surface="mcp", scoped=False)`, byte-identical to the agent's `tools_v<N>.md` text and covered by
the schema snapshot, and `tools/call` goes straight to `call_tool`, the dispatcher the eval uses (same argument
validation, error rendering and trace). `MCPServer` would rebuild the schemas from Python signatures.

Resources (anveshan://videos, the timeline template, clips) and the `investigate` prompt are in resources.py;
the server's instructions and prompt text come from docs/prompts/mcp_v<N>.md (text.py).

What goes over the wire for one call (see docs/concepts/mcp.md §2):
- success:          content = [text the LLM reads (+ a resource_link for cut_clip)], structuredContent = the typed result as JSON, isError = false
- usage/model error: content = [`error: …` with what to do instead], isError = true
- infra failure:     content = [one plain line + ref], isError = true (full traceback only in the log/trace)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import types
from mcp.server import Server

from anveshan.config import Settings
from anveshan.mcp_server.errors import failure_text
from anveshan.mcp_server.resources import clip_link, resource_handlers
from anveshan.mcp_server.sessions import SessionStore, context_opener
from anveshan.mcp_server.text import load_mcp_text
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError
from anveshan.tools.registry import call_tool, tool_schemas

log = logging.getLogger("anveshan.mcp")

# decision 0018 §7. Hints for the host (display, permission rules), not a security boundary.
ANNOTATIONS = {
    "search_events": types.ToolAnnotations(title="Search events", read_only_hint=True, idempotent_hint=True,
                                           open_world_hint=False),
    "get_timeline": types.ToolAnnotations(title="Timeline", read_only_hint=True, idempotent_hint=True,
                                          open_world_hint=False),
    "list_tracks": types.ToolAnnotations(title="Tracked people and vehicles", read_only_hint=True,
                                         idempotent_hint=True, open_world_hint=False),
    "zoom_in": types.ToolAnnotations(title="Look at the footage (paid vision model)", read_only_hint=True,
                                     open_world_hint=True),
    "cut_clip": types.ToolAnnotations(title="Export an evidence clip", read_only_hint=False,
                                      destructive_hint=False, idempotent_hint=True, open_world_hint=False),
}


def mcp_tools(s: Settings) -> list[types.Tool]:
    """The `tools/list` reply: our schemas, renamed field by field (OpenAI `parameters` → MCP `inputSchema`)."""
    out = []
    for t in tool_schemas(s, surface="mcp", scoped=False):
        f = t["function"]
        out.append(types.Tool(name=f["name"], description=f["description"], input_schema=f["parameters"],
                              annotations=ANNOTATIONS.get(f["name"])))
    return out


def build_server(s: Settings, *, mode: str = "process", open_ctx: Callable[[], ToolContext] | None = None,
                 trace_dir: Path | None = None) -> Server:
    """`mode`: "process" for stdio, "connection" for HTTP (sessions.py). `open_ctx` is for tests (a context on
    the test database with a fake embedder); by default each session opens its own DB connection."""
    if s.mcp is None or s.tools is None:
        raise SystemExit("configs/default.yaml needs the `tools:` and `mcp:` sections")
    store = SessionStore(open_ctx or context_opener(s), mode, trace_dir)
    tools = mcp_tools(s)  # built once: the text can't change while the server runs
    text = load_mcp_text(s)

    @asynccontextmanager
    async def lifespan(_server) -> AsyncIterator[dict]:
        try:
            yield {"sessions": store}
        finally:
            store.close()

    async def list_tools(rctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def call(rctx, params: types.CallToolRequestParams) -> types.CallToolResult:
        name, args = params.name, params.arguments or {}
        try:
            async with store.session(rctx) as sess:
                try:
                    out = await call_tool(sess.ctx, name, args)
                except Exception as e:  # noqa: BLE001 - InfraError or a tool bug: logged with a ref, never a crash
                    text, ref = failure_text(name, e)
                    if sess.ctx.trace and isinstance(e, InfraError):
                        sess.ctx.trace[-1]["ref"] = ref
                    return error_result(text)
        except Exception as e:  # noqa: BLE001 - opening the session failed (database down, missing key, …)
            return error_result(failure_text(name, e)[0])
        if out.error_kind is not None:
            return error_result(out.text)
        content: list = [types.TextContent(text=out.text)]
        if name == "cut_clip":  # the file as a resource the host can fetch (decision 0018 §6)
            r = out.result
            link = clip_link(s, r.video_id, r.start_s, r.end_s, r.path)
            if link is not None:
                content.append(link)
        return types.CallToolResult(content=content, structured_content=out.result.model_dump(mode="json"),
                                    is_error=False)

    server = Server("anveshan", version=_version(), title="Anveshan: CCTV investigation tools",
                    instructions=text["instructions"], lifespan=lifespan, on_list_tools=list_tools,
                    on_call_tool=call, **resource_handlers(s, store, text))
    server.sessions = store  # tests look at sessions directly
    return server


def error_result(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(text=text)], is_error=True)


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("anveshan")
    except PackageNotFoundError:
        return "0"
