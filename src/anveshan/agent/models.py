"""Planner models as LangChain chat models. The provider choice lives only here."""

from __future__ import annotations

import asyncio
import json

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable

from anveshan.agent.answer import answer_schema, strict_answer_schema
from anveshan.agent.claude_code import ClaudeCode, check_plan_login
from anveshan.caption.clients import ModelUnavailable
from anveshan.config import Settings


def make_planner(s: Settings, name: str, *, max_tokens: int) -> BaseChatModel:
    p = _planner(s, name)
    max_tokens = p.max_tokens or max_tokens
    if p.provider == "vllm":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=p.model, base_url=p.base_url, api_key="EMPTY", max_tokens=max_tokens, seed=p.seed,
                          timeout=p.timeout_s, max_retries=2)  # the server has no auth; the client wants some key
    if p.provider == "claude_code":
        return ClaudeCode(model=p.model, effort=p.effort, json_schema=answer_schema(), timeout_s=p.timeout_s,
                          limit=asyncio.Semaphore(p.concurrency))
    from langchain_google_genai import ChatGoogleGenerativeAI

    g = s.captioning.gemini
    return ChatGoogleGenerativeAI(model=p.model, api_key=_gemini_key(s), max_tokens=max_tokens,
                                  thinking_budget=p.thinking_budget, thinking_level=p.thinking_level,
                                  timeout=g.timeout_s,
                                  max_retries=g.max_retries + 1)  # it counts the first attempt


def structured(s: Settings, name: str, llm: BaseChatModel) -> Runnable:
    """Messages -> {"raw": AIMessage, "parsed": dict | None}, with the reply held to the answer format."""
    provider = _planner(s, name).provider
    if provider == "claude_code":
        return llm | _parsed
    if provider == "gemini":
        return llm.with_structured_output(answer_schema(), method="json_schema", include_raw=True)
    # vLLM's own parameter: with OpenAI's response_format, the client raises on a cut-off reply instead of returning it
    p = _planner(s, name)
    body = {"structured_outputs": {"json": strict_answer_schema()}, **p.sampling}
    if p.enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": p.enable_thinking}
    return llm.bind(extra_body=body) | _parsed


def _parsed(raw: AIMessage) -> dict:
    try:
        return {"raw": raw, "parsed": json.loads(raw.text)}
    except json.JSONDecodeError:
        return {"raw": raw, "parsed": None}


async def check_planner(s: Settings, name: str) -> dict:
    """Fail before the first question if the model can't be reached. Free: it only reads the model's record."""
    p = _planner(s, name)
    if p.provider == "vllm":
        try:
            async with httpx.AsyncClient(timeout=5) as h:
                served = {m["id"]: m for m in (await h.get(f"{p.base_url.rstrip('/')}/models")).json()["data"]}
        except (httpx.HTTPError, ValueError, KeyError) as e:
            raise ModelUnavailable(f"vLLM not reachable at {p.base_url} ({e}); start {p.model} with `serving/serve.sh`") from e
        if p.model not in served:
            raise ModelUnavailable(f"vLLM serves {sorted(served)}, expected {p.model}")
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
    if p.provider in ("vllm", "claude_code"):
        return 0.0
    if p.model != g.model:
        raise ValueError(f"no prices for planner {p.model}: captioning.gemini's are for {g.model}")
    return (tokens_in * g.price_input_per_mtok + tokens_out * g.price_output_per_mtok) / 1e6


def _planner(s: Settings, name: str):
    if name not in s.models.planner:
        raise ValueError(f"unknown planner {name!r}; models.planner has {sorted(s.models.planner)}")
    return s.models.planner[name]


def _gemini_key(s: Settings) -> str:
    if s.gemini_api_key is None:
        raise ModelUnavailable("GEMINI_API_KEY is not set in .env")
    return s.gemini_api_key.get_secret_value()
