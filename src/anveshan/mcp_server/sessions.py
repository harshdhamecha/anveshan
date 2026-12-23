"""One ToolContext per MCP session (Stage 5b, decision 0018 §1).

A session's context holds the handle tables (`E1`, `T1`, …) and the zoom budget, so "zoom in on E3" works in a
later message, and the budget limits the session. What a session *is* depends on the transport:

- stdio (`mode="process"`): the process. The host starts one server per conversation, so one context for the
  process's life, whichever protocol revision the client speaks.
- HTTP (`mode="connection"`): the SDK's `Connection`. On the handshake-era revisions a connection is one
  `Mcp-Session-Id` and lives across requests; its `state` dict holds our session and its `exit_stack` closes it
  when the SDK drops the session (idle timeout, client DELETE, shutdown). On the stateless 2026-07-28 revision
  the SDK builds a new connection for every request, so each call gets a throwaway context: handles don't carry
  over between calls (a known limit, decision 0018).

Calls in one session run one at a time (`Session.lock`): a host may send tool calls in parallel, and the handle
tables and budget counters aren't safe under that.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.types.version import MODERN_PROTOCOL_VERSIONS

from anveshan.config import Settings
from anveshan.tools.context import ToolContext

log = logging.getLogger("anveshan.mcp")
STATE_KEY = "anveshan.session"


@dataclass
class Session:
    key: str
    ctx: ToolContext
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    written: int = 0  # trace records already appended to the session's file


def context_opener(s: Settings) -> Callable[[], ToolContext]:
    """Opens a session context: its own DB connection, the shared embedding model (loaded on first use, so
    `tools/list` and startup need neither), the MCP budget, vision role and splits."""
    shared: dict[str, Any] = {}

    def open_ctx() -> ToolContext:
        from anveshan.index import db
        from anveshan.index.embed import CachedEmbedder, make_embedder
        from anveshan.tools.context import open_context

        m = s.mcp
        conn = db.connect(s)
        try:
            if "model" not in shared:
                log.info("loading the embedding model %s", s.index.default_model)
                shared["model"] = make_embedder(s)
            return open_context(s, split=m.splits[0], vision=m.vision, surface="mcp", conn=conn,
                                embedder=CachedEmbedder(shared["model"], conn), splits=tuple(m.splits),
                                frame_budget=m.zoom.frame_budget, max_calls=m.zoom.max_calls)
        except BaseException:
            conn.close()
            raise

    return open_ctx


def close_ctx(ctx: ToolContext) -> None:
    try:
        if ctx.conn is not None:
            ctx.conn.close()
    except Exception:  # closing must never take a request down with it
        log.warning("closing a session's database connection failed", exc_info=True)


def _connection(rctx) -> Any:
    """The SDK connection a request arrived on. `ServerRequestContext` doesn't expose it publicly in mcp 2.3.0;
    `ServerSession` keeps it as `_connection`. tests/test_mcp_server.py guards this."""
    conn = getattr(rctx.session, "_connection", None)
    if conn is None or not hasattr(conn, "state"):
        raise RuntimeError("this mcp SDK version has no ServerSession._connection; update sessions._connection")
    return conn


class SessionStore:
    def __init__(self, open_ctx: Callable[[], ToolContext], mode: str, trace_dir: Path | None = None):
        if mode not in ("process", "connection"):
            raise ValueError("mode must be 'process' (stdio) or 'connection' (HTTP)")
        self.open_ctx, self.mode, self.trace_dir = open_ctx, mode, trace_dir
        self._process: Session | None = None
        self._process_lock = asyncio.Lock()

    @asynccontextmanager
    async def session(self, rctx) -> AsyncIterator[Session]:
        """The request's session, locked for the duration of the call."""
        if self.mode == "process":
            async with self._process_lock:  # don't open two contexts if the first calls arrive together
                if self._process is None:
                    self._process = Session("stdio", await asyncio.to_thread(self.open_ctx))
            sess = self._process
            async with sess.lock:
                yield sess
                self._flush(sess)
            return
        conn = _connection(rctx)
        if conn.protocol_version in MODERN_PROTOCOL_VERSIONS:  # stateless: a context for this call only
            sess = Session(f"call-{secrets.token_hex(4)}", await asyncio.to_thread(self.open_ctx))
            try:
                yield sess
                self._flush(sess)
            finally:
                close_ctx(sess.ctx)
            return
        sess = conn.state.get(STATE_KEY)
        if sess is None:
            sess = Session(conn.session_id or f"conn-{secrets.token_hex(4)}", await asyncio.to_thread(self.open_ctx))
            conn.state[STATE_KEY] = sess
            conn.exit_stack.callback(self._closed, sess)
        async with sess.lock:
            yield sess
            self._flush(sess)

    def _closed(self, sess: Session) -> None:
        log.info("session %s closed after %d tool calls", sess.key, sess.ctx.step)
        close_ctx(sess.ctx)

    def close(self) -> None:
        """Shutdown (the server's lifespan): close the stdio session's context."""
        if self._process is not None:
            self._closed(self._process)
            self._process = None

    def _flush(self, sess: Session) -> None:
        """Append the session's new trace records to <trace_dir>/sessions/<key>.jsonl."""
        new = sess.ctx.trace[sess.written:]
        if self.trace_dir is None or not new:
            sess.written = len(sess.ctx.trace)
            return
        path = self.trace_dir / "sessions" / f"{sess.key}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for rec in new:
                f.write(json.dumps(rec, default=str) + "\n")
        sess.written = len(sess.ctx.trace)
