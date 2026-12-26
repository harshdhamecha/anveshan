"""Claude Code (`claude -p`) as a chat model, so a Claude plan can answer eval questions without an API key.

Each call starts clean: an empty folder, our system prompt instead of Claude Code's, no tools, no project notes,
settings or MCP servers. Claude Code still adds a few lines of its own (date, system, account email), so it is
slightly less controlled than the API.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from anveshan.caption.clients import ModelUnavailable


def clean_env() -> dict[str, str]:
    """No API key (it would be billed instead of the plan) and nothing from a Claude Code session we run inside."""
    return {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "CLAUDE"))}


async def _run(*args: str, stdin: str = "", timeout_s: float) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as empty:
        try:
            p = await asyncio.create_subprocess_exec("claude", *args, cwd=empty, env=clean_env(), stdin=-1, stdout=-1,
                                                     stderr=-1)
        except FileNotFoundError as e:
            raise ModelUnavailable("the `claude` command is not installed") from e
        try:
            out, err = await asyncio.wait_for(p.communicate(stdin.encode()), timeout_s)
        except BaseException as e:
            if p.returncode is None:
                p.kill()
                await p.wait()
            if isinstance(e, TimeoutError):
                raise ModelUnavailable(f"claude gave no answer in {timeout_s:g} s") from e
            raise
    return p.returncode, out.decode(), err.decode()


async def check_plan_login() -> dict:
    code, out, err = await _run("auth", "status", timeout_s=30)
    try:
        st = json.loads(out)
    except json.JSONDecodeError:
        raise ModelUnavailable(f"claude auth status failed ({code}): {(err or out)[:200]}") from None
    if not st.get("loggedIn") or st.get("authMethod") != "claude.ai":
        raise ModelUnavailable("Claude Code is not logged in with a Claude plan; run `claude auth login`")
    return {"plan": st.get("subscriptionType"), "claude_code": (await _run("--version", timeout_s=30))[1].strip()}


def as_prompt(messages: list[BaseMessage]) -> tuple[str, str]:
    """(system, user). A retry's earlier reply and correction are put under headings: `claude -p` takes one message."""
    system = "\n\n".join(m.text for m in messages if m.type == "system")
    rest = [m for m in messages if m.type != "system"]
    if len(rest) == 1:
        return system, rest[0].text
    return system, "\n\n".join(("Your earlier answer:\n" if m.type == "ai" else "") + m.text for m in rest)


class ClaudeCode(BaseChatModel):
    model: str
    effort: str
    json_schema: dict
    timeout_s: float
    limit: Any  # asyncio.Semaphore: each call is its own process

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        return asyncio.run(self._agenerate(messages, stop, None, **kw))

    async def _agenerate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        system, user = as_prompt(messages)
        async with self.limit:
            code, out, err = await _run(
                "-p", "--model", self.model, "--effort", self.effort, "--safe-mode", "--tools", "", "--strict-mcp-config",
                "--no-session-persistence", "--system-prompt", system, "--output-format", "json",
                "--json-schema", json.dumps(self.json_schema), stdin=user, timeout_s=self.timeout_s)
        return ChatResult(generations=[ChatGeneration(message=self.read(code, out, err))])

    def read(self, code: int, out: str, err: str) -> AIMessage:
        try:
            r = json.loads(out)
        except json.JSONDecodeError:
            raise ModelUnavailable(f"claude failed ({code}): {(err or out)[:300]}") from None
        if set(r.get("modelUsage") or {self.model}) != {self.model}:
            raise ModelUnavailable(f"answered by {sorted(r['modelUsage'])}, expected only {self.model}")
        answer = r.get("structured_output")
        if answer is None and (code or r.get("is_error")) and r.get("subtype") != "error_max_structured_output_retries":
            raise ModelUnavailable(f"claude failed ({code}): {str(r.get('result') or r.get('subtype'))[:300]}")
        u = r.get("usage") or {}
        tin = sum(u.get(k) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        tout = u.get("output_tokens") or 0
        thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
        return AIMessage(json.dumps(answer) if answer is not None else "",
                         response_metadata={"finish_reason": r.get("stop_reason"), "list_price_usd": r.get("total_cost_usd")},
                         usage_metadata={"input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout,
                                         "output_token_details": {"reasoning": thinking}})
