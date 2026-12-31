"""Claude Code (`claude -p`) as a chat model, so a Claude plan can answer eval questions without an API key.

Each call starts clean: an empty folder, our system prompt instead of Claude Code's, no tools, no project notes,
settings or MCP servers. Claude Code still adds a few lines of its own (date, system, account email), so it is
slightly less controlled than the API.

As the agent's planner (`bind_tools`) it still has no tools of its own: ours are described in the text, and its JSON reply
names one of them. We turn that into an ordinary tool call, so our loop runs it. One tool call per step, and Claude's
thinking isn't carried from one step to the next.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

from anveshan.caption.clients import ModelUnavailable
from anveshan.tools.prompts import SystemUserPrompt

log = logging.getLogger(__name__)
MAX_ASKS = 3  # per step, see read_events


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


def read_events(out: str) -> tuple[str, list[str]]:
    """(the final result line, our tools that Claude tried to call itself). Such a call fails inside Claude Code with "No
    such tool available". Usually it then sends the same call the right way, which is fine. But it can also decide that
    its tools are broken and answer with a guess, and nothing in the final result would show that."""
    events = [json.loads(x) for x in out.splitlines() if x.startswith("{")]
    tried = [b["name"] for e in events if e.get("type") == "assistant" for b in e["message"]["content"]
             if b["type"] == "tool_use" and b["name"] != "StructuredOutput"]
    return next((json.dumps(e) for e in events if e.get("type") == "result"), ""), tried


def one_call_schema(tools: list[dict]) -> dict:
    """{"call": {"tool": <name>, "args": …}}, with one variant per tool. The wrapper is there because the outermost level
    must be a plain object."""
    def variant(f: dict) -> dict:
        return {"type": "object", "additionalProperties": False, "required": ["tool", "args"],
                "properties": {"tool": {"const": f["name"]}, "args": f["parameters"]}}

    return {"type": "object", "additionalProperties": False, "required": ["call"],
            "properties": {"call": {"anyOf": [variant(t["function"]) for t in tools]}}}


def as_agent_prompt(messages: list[BaseMessage], tools: list[dict], p: SystemUserPrompt) -> tuple[str, str]:
    """(system, user): the agent's prompt and our tools; then everything said so far, in order."""
    def shown(m: BaseMessage) -> str:
        if m.type == "ai":
            calls = ["Your reply:\n" + json.dumps({"call": {"tool": c["name"], "args": c["args"]}}, ensure_ascii=False)
                     for c in m.tool_calls]
            return "\n".join([*([m.text] if m.text.strip() else []), *calls])
        return f"Result of {m.name}:\n<tool_result>\n{m.text}\n</tool_result>" if m.type == "tool" else m.text

    listed = "\n\n".join(f"{t['function']['name']}: {t['function']['description']}" for t in tools)
    system = "\n\n".join([*(m.text for m in messages if m.type == "system"), p.system.replace("{tools}", listed)])
    return system, p.user.replace("{history}", "\n\n".join(shown(m) for m in messages if m.type != "system"))


class ClaudeCode(BaseChatModel):
    model: str
    effort: str
    json_schema: dict
    timeout_s: float
    limit: Any  # asyncio.Semaphore: each call is its own process
    tools_prompt: Any = None  # SystemUserPrompt claude_tools_v<N>: only for bind_tools

    @property
    def _llm_type(self) -> str:
        return "claude-code"

    def bind_tools(self, tools, *, tool_choice=None, **kw):
        """Every reply is one of these calls, so `tool_choice` is always in effect "any"."""
        if self.tools_prompt is None:
            raise ValueError("this planner has no tools_prompt_version in the config")
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools])

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        return asyncio.run(self._agenerate(messages, stop, None, **kw))

    async def _agenerate(self, messages, stop=None, run_manager=None, tools=None, **kw) -> ChatResult:
        system, user = as_agent_prompt(messages, tools, self.tools_prompt) if tools else as_prompt(messages)
        schema = one_call_schema(tools) if tools else self.json_schema
        if not tools:
            return ChatResult(generations=[ChatGeneration(message=self.read(*await self._ask(system, user, schema, "json")))])
        for _ in range(MAX_ASKS):
            code, out, err = await self._ask(system, user, schema, "stream-json", "--verbose")
            result, tried = read_events(out)
            m = self.read(code, result, err)
            call = json.loads(m.text)["call"] if m.text else None
            if not tried or (call and call["tool"] == tried[0]):
                break
            log.warning("claude called %s itself and then replied with %s; asking again", tried, call and call["tool"])
        else:
            raise ModelUnavailable(f"claude called tools itself and then gave up on them, {MAX_ASKS} times")
        if call:
            m = m.model_copy(update={"content": "", "tool_calls": [
                {"name": call["tool"], "args": call["args"], "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}]})
        return ChatResult(generations=[ChatGeneration(message=m)])

    async def _ask(self, system: str, user: str, schema: dict, *output: str) -> tuple[int, str, str]:
        async with self.limit:
            return await _run(
                "-p", "--model", self.model, "--effort", self.effort, "--safe-mode", "--tools", "", "--strict-mcp-config",
                "--no-session-persistence", "--system-prompt", system, "--output-format", *output,
                "--json-schema", json.dumps(schema), stdin=user, timeout_s=self.timeout_s)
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
