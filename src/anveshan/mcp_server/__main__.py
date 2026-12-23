"""Run the MCP server (Stage 5b, decision 0018).

    uv run python -m anveshan.mcp_server                       # stdio: what Claude Code / Claude Desktop start
    uv run python -m anveshan.mcp_server --transport http      # streamable HTTP at mcp.http.{host,port,path}

On stdio, stdout *is* the protocol: one stray print corrupts it. So logging goes to stderr and is configured
before anything else is imported, and nothing heavy (database, embedding model) is touched until the first
tool call: the host's handshake and `tools/list` must answer fast, and must work with the database down.

Each run writes runs/mcp/<transport>/<timestamp>_<git>/: mcp.log, manifest.json and sessions/<session>.jsonl
(every tool call's trace record).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time

# Before importing anything of ours or a third party's, which might log or print while loading.
logging.basicConfig(stream=sys.stderr, level=logging.INFO)

T0 = time.perf_counter()
log = logging.getLogger("anveshan.mcp")


def main(argv: list[str] | None = None) -> int:
    from anveshan.config import ROOT, load_settings

    s = load_settings()
    if s.mcp is None:
        raise SystemExit("configs/default.yaml has no `mcp:` section")
    p = argparse.ArgumentParser(prog="python -m anveshan.mcp_server", description=__doc__.split("\n\n")[0])
    p.add_argument("--transport", choices=("stdio", "http"), default=s.mcp.transport)
    p.add_argument("--port", type=int, default=s.mcp.http.port, help="HTTP only")
    args = p.parse_args(argv)

    from importlib.metadata import version

    from anveshan.ingest import runlog
    from anveshan.mcp_server.server import build_server
    from anveshan.mcp_server.text import load_mcp_text

    run = runlog.start_run(s.paths.runs, runlog.run_folder("mcp", args.transport), "mcp")  # handlers write to stderr + mcp.log
    for noisy in ("httpx", "httpcore", "mcp.server.lowlevel.server", "mcp.server.streamable_http"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    mode = "process" if args.transport == "stdio" else "connection"
    server = build_server(s, mode=mode, trace_dir=run)
    text = load_mcp_text(s)
    http = s.mcp.http.model_dump() | {"port": args.port}
    runlog.write_json_atomic({
        "git": runlog.git_info(),
        "config_sha256": hashlib.sha256((ROOT / "configs" / "default.yaml").read_bytes()).hexdigest(),
        "transport": args.transport, "session_mode": mode, "mcp": s.mcp.model_dump(mode="json") | {"http": http},
        "tools_prompt_version": s.tools.prompt_version,
        "mcp_text": {"version": text.version, "sha256": text.sha256},
        "packages": {n: version(n) for n in ("mcp", "anveshan")},
    }, run / "manifest.json")
    log.info("anveshan MCP server (%s) ready in %.2f s; run folder %s", args.transport, time.perf_counter() - T0, run)

    if args.transport == "stdio":
        import anyio

        anyio.run(_stdio, server)
    else:
        import uvicorn

        h = s.mcp.http
        app = server.streamable_http_app(streamable_http_path=h.path, session_idle_timeout=h.session_idle_s,
                                         max_sessions=h.max_sessions, host=h.host)
        log.info("listening on http://%s:%d%s", h.host, args.port, h.path)
        uvicorn.run(app, host=h.host, port=args.port, log_config=None, log_level="warning")
    return 0


async def _stdio(server) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    sys.exit(main())
