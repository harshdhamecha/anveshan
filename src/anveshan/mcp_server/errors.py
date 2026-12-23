"""Infrastructure failures as a person reads them over MCP (Stage 5b, decision 0018 §4).

In the eval an InfraError is raised to the harness and never shown to the planner. Over MCP a person is on the
other end, so it becomes an ordinary `isError` tool result: one line that says what is unavailable in plain
words, what to do, and a short reference. The full exception (which can hold hosts, ports, paths or SQL) goes to
the log and the session trace under the same reference, never into the result.

    error: search_events could not run (the search ranking service is not responding). Try again shortly;
    if it keeps failing, report ref 3f9c1a.
"""

from __future__ import annotations

import logging
import secrets

log = logging.getLogger("anveshan.mcp")


def _causes() -> list[tuple[tuple[type[BaseException], ...], str]]:
    """(exception types, plain words), checked in order along the exception chain; imports kept lazy."""
    import httpx
    import openai
    import psycopg
    from google.genai import errors as genai_errors

    from anveshan.caption.clients import ModelUnavailable
    from anveshan.index.db import DatabaseUnavailable
    from anveshan.index.rerank import RerankerUnavailable

    return [((DatabaseUnavailable, psycopg.Error), "the video index database is not reachable"),
            ((RerankerUnavailable,), "the search ranking service is not responding"),
            ((ModelUnavailable, genai_errors.APIError, openai.APIError), "the vision model is not available"),
            ((httpx.TransportError, ConnectionError, TimeoutError), "a model service is not reachable")]


def _chain(e: BaseException) -> list[BaseException]:
    out, seen = [], set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        out.append(e)
        e = e.__cause__ or e.__context__
    return out


def plain_cause(e: BaseException) -> str | None:
    """Plain words for what failed, or None when it isn't a known infrastructure failure."""
    from anveshan.tools.errors import InfraError

    chain = _chain(e)
    for types, words in _causes():
        if any(isinstance(x, types) for x in chain):
            return words
    if any(isinstance(x, InfraError) and "ffmpeg" in str(x) for x in chain):
        return "exporting the video clip failed"
    return None


def failure_text(tool: str, e: BaseException) -> tuple[str, str]:
    """(the one line shown to the person, its ref). Logs the full traceback under the ref."""
    ref = secrets.token_hex(3)
    words = plain_cause(e)
    if words is None:
        text = f"error: {tool} failed with an internal error. If it keeps failing, report ref {ref}."
    else:
        text = f"error: {tool} could not run ({words}). Try again shortly; if it keeps failing, report ref {ref}."
    log.error("ref %s: %s failed: %s: %s", ref, tool, type(e).__name__, e, exc_info=e)
    return text, ref
