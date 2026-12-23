"""The three kinds of tool failure (Stage 5a, Part A).

- ToolUsageError: the planner's fault (bad argument, span outside the video, budget spent). Rendered to the
  LLM as `error: <message>`; the message always says what to do instead.
- ToolModelError: the vision model gave no valid answer (twice). Also rendered: the planner can retry or
  move on. No zoom budget is used, but the tokens were paid for, so `usage` carries them to the trace.
- InfraError: a model server, the database or ffmpeg is unreachable. Never rendered to the LLM: it is
  raised to the caller, so the harness marks the question as an infrastructure failure instead of scoring
  a wrong answer the agent never had a chance to get right.

Empty results are not errors: they are normal results whose text says what was searched.
"""

from __future__ import annotations


class ToolError(Exception):
    kind = "tool"


class ToolUsageError(ToolError):
    kind = "usage"


class ToolModelError(ToolError):
    kind = "model_output"

    def __init__(self, message: str, usage: dict | None = None):
        super().__init__(message)
        self.usage = usage or {}


class InfraError(RuntimeError):
    kind = "infra"


def infra_exceptions() -> tuple[type[BaseException], ...]:
    """Exception types that mean "the infrastructure failed", wrapped as InfraError by the dispatcher."""
    import httpx
    import openai
    import psycopg
    from google.genai import errors as genai_errors

    from anveshan.caption.clients import ModelUnavailable
    from anveshan.index.db import DatabaseUnavailable
    from anveshan.index.rerank import RerankerUnavailable

    return (ModelUnavailable, RerankerUnavailable, DatabaseUnavailable, psycopg.OperationalError,
            psycopg.InterfaceError, openai.APIConnectionError, openai.APITimeoutError,
            openai.InternalServerError, httpx.TransportError, genai_errors.APIError, ConnectionError)
