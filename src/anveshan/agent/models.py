"""Planner models as LangChain chat models. The provider choice lives only here."""

from __future__ import annotations

import asyncio
import json

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from anveshan.agent.answer import (
    answer_schema,
    asks_yes_no,
    held_to,
    strict_answer_schema,
)
from anveshan.agent.claude_code import ClaudeCode, check_plan_login
from anveshan.caption.clients import ModelUnavailable
from anveshan.config import Settings
from anveshan.tools.prompts import load_system_user

LOCAL = ("vllm", "llamacpp")  # our own servers, with OpenAI's API


def make_planner(s: Settings, name: str, *, max_tokens: int) -> BaseChatModel:
    p = _planner(s, name)
    max_tokens = p.max_tokens or max_tokens
    if p.provider in LOCAL:
        from anveshan.agent.local import LocalPlanner

        return LocalPlanner(model=p.model, base_url=p.base_url, api_key="EMPTY", max_tokens=max_tokens, seed=p.seed,
                            extra_body=_extras(p) or None, format_field=_format_field(p),
                            describe_format=p.describe_format,  # for the agent; `structured` sends its own
                            timeout=p.timeout_s, max_retries=2)  # the server has no auth; the client wants some key
    if p.provider == "claude_code":
        return ClaudeCode(model=p.model, effort=p.effort, json_schema=answer_schema(), timeout_s=p.timeout_s,
                          limit=asyncio.Semaphore(p.concurrency),
                          tools_prompt=load_system_user("claude_tools", p.tools_prompt_version) if p.tools_prompt_version else None)
    from langchain_google_genai import ChatGoogleGenerativeAI

    g = s.captioning.gemini
    return ChatGoogleGenerativeAI(model=p.model, api_key=_gemini_key(s), max_tokens=max_tokens,
                                  thinking_budget=p.thinking_budget, thinking_level=p.thinking_level,
                                  timeout=g.timeout_s,
                                  max_retries=g.max_retries + 1)  # it counts the first attempt


def only_yes_no(s: Settings, name: str, question: str) -> bool:
    """Must this planner answer this question with yes or no? Gemma says "not_found" where the prompt asks for "no"."""
    return _planner(s, name).strict_yes_no and asks_yes_no(question)


def structured(s: Settings, name: str, llm: BaseChatModel, yes_no_only: bool = False) -> Runnable:
    """Messages -> {"raw": AIMessage, "parsed": dict | None}, with the reply held to the answer format."""
    provider = _planner(s, name).provider
    if provider == "claude_code":
        return llm | _parsed
    if provider == "gemini":
        return llm.with_structured_output(answer_schema(), method="json_schema", include_raw=True)
    # The server's own parameter: with OpenAI's response_format, the client raises on a cut-off reply instead of returning it
    p = _planner(s, name)
    return llm.bind(extra_body={**held_to(_format_field(p), strict_answer_schema(yes_no_only=yes_no_only)), **_extras(p)}) | _parsed


def _format_field(p) -> str:
    return "json_schema" if p.provider == "llamacpp" else "structured_outputs"


def _extras(p) -> dict:
    """The planner's own sampling and thinking setting, sent with every request."""
    think = {} if p.enable_thinking is None else {"chat_template_kwargs": {"enable_thinking": p.enable_thinking}}
    effort = {} if p.reasoning_effort is None else {"reasoning_effort": p.reasoning_effort}
    return {**p.sampling, **think, **effort}


def _parsed(raw: AIMessage) -> dict:
    try:
        return {"raw": raw, "parsed": json.loads(raw.text)}
    except json.JSONDecodeError:
        return {"raw": raw, "parsed": None}


async def check_planner(s: Settings, name: str) -> dict:
    """Fail before the first question if the model can't be reached. Free: it only reads the model's record."""
    p = _planner(s, name)
    if p.provider in LOCAL:
        try:
            async with httpx.AsyncClient(timeout=5) as h:
                served = {m["id"]: m for m in (await h.get(f"{p.base_url.rstrip('/')}/models")).json()["data"]}
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise ModelUnavailable(f"{p.provider} not reachable at {p.base_url} ({e}); start {p.model} with `serving/serve.sh`") from e
        if p.model not in served:
            raise ModelUnavailable(f"{p.provider} serves {sorted(served)}, expected {p.model}")
        return {"model": p.model, "max_model_len": served[p.model].get("max_model_len")}
    if p.provider == "claude_code":
        return {"model": p.model, "effort": p.effort, **await check_plan_login()}
    from google import genai

    try:
        m = await genai.Client(api_key=_gemini_key(s)).aio.models.get(model=p.model)
    except Exception as e:
        raise ModelUnavailable(f"planner {p.model} not available: {type(e).__name__}: {e}") from e
    return {"model": m.name, "version": m.version}


def planner_cost_usd(s: Settings, name: str, tokens_in: int, tokens_out: int) -> float:
    """`tokens_out` includes thinking. A local model or a Claude plan adds no bill."""
    p, g = _planner(s, name), s.captioning.gemini
    if p.provider in (*LOCAL, "claude_code"):
        return 0.0
    prices = p if p.price_input_per_mtok is not None else g
    if prices is g and p.model != g.model:
        raise ValueError(f"no prices for planner {p.model}: captioning.gemini's are for {g.model}")
    return (tokens_in * prices.price_input_per_mtok + tokens_out * prices.price_output_per_mtok) / 1e6


def _planner(s: Settings, name: str):
    if name not in s.models.planner:
        raise ValueError(f"unknown planner {name!r}; models.planner has {sorted(s.models.planner)}")
    return s.models.planner[name]


def _gemini_key(s: Settings) -> str:
    if s.gemini_api_key is None:
        raise ModelUnavailable("GEMINI_API_KEY is not set in .env")
    return s.gemini_api_key.get_secret_value()
