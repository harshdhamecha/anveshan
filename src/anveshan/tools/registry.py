"""The tool registry and the one dispatcher every surface calls (Stage 5a, Part A).

    out = await call_tool(ctx, "search_events", {"query": "a man breaks a car window"})
    out.text      # exactly what the planner reads
    out.result    # the typed result (tests, traces, the UI, MCP structuredContent)

Surfaces: the agent may have search_events, get_timeline, zoom_in and list_tracks, and `ctx.tools` can narrow that further
(agent.tool_sets); cut_clip is for MCP and the API only (a clip is for a person to watch; it doesn't help answer).
`trial` is for tools that have not proven themselves: find_boundaries is only there (anveshan.eval.boundary_eval).

The dispatcher validates the arguments (a validation error becomes a usage error that names the field),
runs the tool, times it and appends one trace record. A usage or model-output error is rendered to the LLM
as `error: …`; an infrastructure failure is recorded and re-raised as InfraError, never shown to the LLM.
"""

from __future__ import annotations

import time
from collections.abc import Collection
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, ValidationError

from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError, ToolError, infra_exceptions
from anveshan.tools.prompts import load_tool_prompts, only_for, prompt_values
from anveshan.tools.schemas import gemini_declaration, openai_tool, parameters_schema

SURFACES = ("agent", "mcp", "api", "trial")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    args: type[BaseModel]
    fn: Any  # async (ctx, args) -> result with .render(scoped)
    surfaces: frozenset[str]


@dataclass
class ToolOutput:
    name: str
    text: str
    result: BaseModel | None
    error_kind: str | None  # None | usage | model_output


@lru_cache(maxsize=1)
def tool_specs() -> dict[str, ToolSpec]:
    from anveshan.tools.boundaries import find_boundaries
    from anveshan.tools.clip import cut_clip
    from anveshan.tools.schemas import (
        BoundariesArgs,
        ClipArgs,
        SearchArgs,
        TimelineArgs,
        TracksArgs,
        ZoomArgs,
    )
    from anveshan.tools.search import search_events
    from anveshan.tools.timeline import get_timeline
    from anveshan.tools.tracks import list_tracks
    from anveshan.tools.zoom import zoom_in

    every = frozenset(SURFACES)
    specs = [ToolSpec("search_events", SearchArgs, search_events, every),
             ToolSpec("get_timeline", TimelineArgs, get_timeline, every),
             ToolSpec("zoom_in", ZoomArgs, zoom_in, every),
             ToolSpec("find_boundaries", BoundariesArgs, find_boundaries, frozenset({"trial"})),
             ToolSpec("list_tracks", TracksArgs, list_tracks, every),
             ToolSpec("cut_clip", ClipArgs, cut_clip, frozenset({"mcp", "api"}))]
    return {t.name: t for t in specs}


def tools_for(surface: str, names: Collection[str] | None = None) -> list[ToolSpec]:
    """`names` narrows the surface's tools to these."""
    if surface not in SURFACES:
        raise ValueError(f"surface must be one of {SURFACES}")
    have = [t for t in tool_specs().values() if surface in t.surfaces]
    if names is None:
        return have
    if unknown := set(names) - {t.name for t in have}:
        raise ValueError(f"not tools of the {surface} surface: {', '.join(sorted(unknown))}")
    return [t for t in have if t.name in names]


def tool_schemas(s, *, surface: str, scoped: bool, fmt: str = "openai", names: Collection[str] | None = None) -> list[dict]:
    """The tool list a planner gets: `openai` (vLLM and OpenAI-compatible endpoints) or `gemini`
    (kwargs for google.genai.types.FunctionDeclaration). Identical text for every planner."""
    tools = tools_for(surface, names)
    p = load_tool_prompts(s.tools.prompt_version, prompt_values(s), {t.name for t in tools})
    out = []
    for t in tools:
        if t.name not in p.tools:
            raise KeyError(f"tools prompt v{p.version} has no section for {t.name}")
        params = parameters_schema(t.name, t.args, p, scoped)
        out.append((openai_tool if fmt == "openai" else gemini_declaration)(t.name, p.tools[t.name], params))
    return out


def _validation_message(e: ValidationError) -> str:
    parts = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "arguments"
        msg = err["msg"].removeprefix("Value error, ")
        if err["type"] == "extra_forbidden":
            msg = "is not an argument of this tool"
        elif err["type"] == "missing":
            msg = "is required"
        parts.append(f"{loc} {msg}")
    return "bad arguments: " + "; ".join(parts)


async def call_tool(ctx: ToolContext, name: str, args: dict | None) -> ToolOutput:
    specs = {t.name: t for t in tools_for(ctx.surface, ctx.tools)}
    ctx.step += 1
    rec = {"step": ctx.step, "tool": name, "args": args, "surface": ctx.surface, "vision": ctx.vision,
           "caption_tag": ctx.caption_tag, "tools_prompt_version": ctx.s.tools.prompt_version,
           "rendered": None, "result": None, "latency_s": None, "tokens_in": None, "tokens_out": None,
           "cost_usd": None, "cached": None, "error_kind": None, "error": None}
    t0 = time.perf_counter()
    result, error_kind, usage = None, None, None
    try:
        if name not in specs:
            raise _Usage(f"unknown tool {name!r}; available: {', '.join(specs)}")
        try:
            parsed = specs[name].args.model_validate(args or {})
        except ValidationError as e:
            raise _Usage(_validation_message(e)) from None
        result = await specs[name].fn(ctx, parsed)
        text = only_for(result.render(scoped=ctx.video_id is not None), set(specs))
    except _Usage as e:
        error_kind, text = "usage", f"error: {e}"
    except ToolError as e:
        error_kind, text = e.kind, f"error: {e}"
        usage = getattr(e, "usage", None)  # a failed model call still cost tokens
    except InfraError as e:
        _finish(ctx, rec, t0, None, None, "infra", str(e))
        raise
    except infra_exceptions() as e:
        _finish(ctx, rec, t0, None, None, "infra", f"{type(e).__name__}: {e}")
        raise InfraError(f"{name}: {type(e).__name__}: {e}") from e
    _finish(ctx, rec, t0, text, result, error_kind, text if error_kind else None, usage)
    return ToolOutput(name, text, result, error_kind)


class _Usage(Exception):
    pass


def _finish(ctx: ToolContext, rec: dict, t0: float, text, result, error_kind, error,
            usage: dict | None = None) -> None:
    usage = usage or getattr(result, "usage", None) or {}
    rec.update(rendered=text, result=result.model_dump(mode="json") if result is not None else None,
               latency_s=round(time.perf_counter() - t0, 4), error_kind=error_kind, error=error,
               handles=ctx.handles(), **{k: usage.get(k) for k in ("tokens_in", "tokens_out", "cost_usd", "cached")})
    ctx.trace.append(rec)
