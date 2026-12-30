"""Try the tools by hand, seeing exactly the text a planner would see (Stage 5a, G6).

    uv run python -m anveshan.tools try --video Abuse037_x264 --vision gemini [--split dev] [--no-rerank]
    uv run python -m anveshan.tools schemas [--fmt openai|gemini] [--unscoped] [--surface agent|mcp|api|trial]

In `try`, type one call per line, `tool key=value ...` (quote values with spaces):

    search_events query="a man takes a bag" after=30
    get_timeline from_s=0 to_s=60
    list_tracks from_s=40 to_s=70 kind=all
    zoom_in from_s=52 to_s=60 question="Does the man put something in his pocket?" region=T2

`budget` shows the zoom budget, `trace` the last call's trace record, `help` the tool list, `quit` leaves.
Budgets are enforced as in the agent; zoom_in makes a real (cached) vision-model call.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import sys

from anveshan.config import load_settings
from anveshan.tools.errors import InfraError
from anveshan.tools.frames import budget_line
from anveshan.tools.registry import SURFACES


def parse_call(line: str) -> tuple[str, dict]:
    parts = shlex.split(line)
    name, args = parts[0], {}
    for p in parts[1:]:
        if "=" not in p:
            raise ValueError(f"expected key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            args[k] = json.loads(v)  # numbers stay numbers
        except json.JSONDecodeError:
            args[k] = v
    return name, args


async def repl(args) -> int:
    from anveshan.tools.context import open_context
    from anveshan.tools.registry import call_tool, tools_for

    s = load_settings()
    ctx = open_context(s, split=args.split, vision=args.vision, video_id=args.video, surface=args.surface,
                       rerank=args.rerank)
    v = ctx.video(args.video)
    z = s.tools.zoom
    print(f"{v.video_id} ({v.category}, {v.duration_s:.1f} s), vision {args.vision} → captions {ctx.caption_tag}; "
          f"tools: {', '.join(t.name for t in tools_for(ctx.surface))}")
    while True:
        try:
            line = input("tool> ").strip()
        except EOFError:
            return 0
        if not line:
            continue
        if line in ("quit", "exit"):
            return 0
        if line == "help":
            print(__doc__)
            continue
        if line == "budget":
            print(budget_line(ctx.frames_left, ctx.calls_left, z.max_frames, z.max_fps, z.min_span_s))
            continue
        if line == "trace":
            print(json.dumps(ctx.trace[-1] if ctx.trace else {}, indent=1, default=str))
            continue
        try:
            name, a = parse_call(line)
            out = await call_tool(ctx, name, a)
        except ValueError as e:
            print(f"(could not parse: {e})")
            continue
        except InfraError as e:
            print(f"(infrastructure failure, not shown to a planner: {e})")
            continue
        print(out.text)
        print(f"({len(out.text)} chars ≈ {len(out.text) // 4} tokens)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("try")
    t.add_argument("--video", required=True)
    t.add_argument("--vision", choices=["gemini", "qwen"], default="gemini")
    t.add_argument("--split", default="dev")
    t.add_argument("--surface", choices=SURFACES, default="agent")
    t.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None,
                   help="rerank search results (default: index.rerank.enabled); needs the reranker server")
    sc = sub.add_parser("schemas")
    sc.add_argument("--fmt", choices=["openai", "gemini"], default="openai")
    sc.add_argument("--surface", choices=SURFACES, default="agent")
    sc.add_argument("--unscoped", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "schemas":
        from anveshan.tools.registry import tool_schemas

        print(json.dumps(tool_schemas(load_settings(), surface=args.surface, scoped=not args.unscoped, fmt=args.fmt),
                         indent=1, ensure_ascii=False))
        return 0
    return asyncio.run(repl(args))


if __name__ == "__main__":
    sys.exit(main())
