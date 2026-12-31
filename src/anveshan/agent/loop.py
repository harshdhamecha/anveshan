"""The agent (Stage 7b, Part D): the planner chooses its next tool after seeing the last result.

    agent = Agent(settings, "gemini", make_planner(...), "captions")
    outcome = await agent(question, ctx)        # the same call as Rag, so the harness and the scorer don't change

The loop is LangChain's `create_agent`; the limits are ours (middleware.py). The final answer is one more tool,
FinalAnswer (`ToolStrategy`), so at every step the planner must call a tool or answer. The planner sees the video's
length, the question and the tool results, never the video id.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool
from pydantic import ConfigDict, Field

from anveshan.agent.answer import Answer
from anveshan.agent.middleware import PlannerGuard, Run, ToolGuard
from anveshan.agent.models import only_yes_no, planner_cost_usd
from anveshan.agent.rag import Outcome, llm_exceptions
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError
from anveshan.tools.prompts import load_system_user, only_for
from anveshan.tools.registry import call_tool, tool_schemas
from anveshan.tools.render import t


def _every_field_required(schema: dict) -> None:
    """As in RAG's answer_schema: a field that doesn't fit the kind is null, not left out. Left optional, Gemini gave
    a start without an end."""
    schema["required"] = list(schema["properties"])
    schema.pop("additionalProperties", None)  # Gemini doesn't know it; parse_answer still refuses extra fields


class FinalAnswer(Answer):
    """Give the final answer to the question. This ends the investigation."""

    model_config = ConfigDict(json_schema_extra=_every_field_required)

    reason: str = Field(description="One or two short sentences: which tool results decide the answer, and why.")
    evidence: list[str] = Field(description="Handles from the tool results the answer relies on, e.g. E2. Empty if none.")


class Agent:
    def __init__(self, s, planner: str, llm: BaseChatModel, tool_set: str):
        self.s, self.cfg, self.planner, self.llm, self.tool_set = s, s.agent, planner, llm, tool_set
        if own := s.models.planner[planner].max_input_tokens:
            self.cfg = s.agent.model_copy(update={"max_input_tokens": own})
        self.tools = tuple(s.agent.tool_sets[tool_set])
        self.schemas = tool_schemas(s, surface="agent", scoped=True, names=self.tools)
        p = load_system_user("agent", s.models.planner[planner].agent_prompt_version or s.agent.prompt_version)
        self.prompt = replace(p, system=only_for(p.system, set(self.tools)))

    def sent_with_every_step(self) -> dict:
        """Beside the messages: the tools and the answer format."""
        return {"tools": self.schemas, "answer": FinalAnswer.model_json_schema()}

    async def __call__(self, question: str, ctx: ToolContext) -> Outcome:
        if not question.strip() or len(question) > self.cfg.max_question_chars:
            raise ValueError(f"a question must have 1 to {self.cfg.max_question_chars} characters")
        t0 = time.perf_counter()
        ctx.tools = self.tools
        duration = ctx.video(None).duration_s
        run = Run(ctx, self.cfg, duration, lambda tin, tout: planner_cost_usd(self.s, self.planner, tin, tout))
        user = self.prompt.user.format(duration=t(duration), question=question)
        try:
            async with asyncio.timeout(self.cfg.timeout_s):
                await self._graph(run, question).ainvoke({"messages": [HumanMessage(user)]})
        except (InfraError, TimeoutError, *llm_exceptions()) as e:
            err = e if isinstance(e, InfraError) else InfraError(f"{type(e).__name__}: {e}")
            err.cost_usd = run.planner_cost + run.vision_cost  # calls before the failure were paid for
            raise err from (None if err is e else e)
        return Outcome(run.answer, self._trace(question, user, run, time.perf_counter() - t0))

    def _graph(self, run: Run, question: str):
        def tool(schema: dict) -> StructuredTool:
            f = schema["function"]

            async def call(**args) -> str:
                return (await call_tool(run.ctx, f["name"], args)).text

            return StructuredTool(name=f["name"], description=f["description"], args_schema=f["parameters"], coroutine=call)

        llm = self.llm.model_copy(update={"yes_no_only": True}) if only_yes_no(self.s, self.planner, question) else self.llm
        return create_agent(llm, [tool(x) for x in self.schemas], system_prompt=self.prompt.system,
                            middleware=[PlannerGuard(run, FinalAnswer.__name__), ToolGuard(run)],
                            response_format=ToolStrategy(FinalAnswer))

    def _trace(self, question: str, user: str, run: Run, latency_s: float) -> dict:
        vision = [r for r in run.ctx.trace if r["cost_usd"] is not None]
        return {"question": question, "system": self.prompt.system, "user": user, "steps": run.steps,
                "hits": shown_events(run.steps, run.ctx.trace), "handles": run.ctx.handles(),
                "answer": run.answer.model_dump() if run.answer else None, "stop_reason": run.stop_reason,
                "forced": run.forced, "retries": min(run.n_invalid, 1), "frames_used": run.ctx.frames_used,
                "planner_cost_usd": run.planner_cost, "vision_cost_usd": run.vision_cost,
                "cost_usd": run.planner_cost + run.vision_cost, "vision_calls": len(vision), "latency_s": round(latency_s, 3),
                **{k: sum(x[k] for x in run.steps) for k in ("tokens_in", "tokens_out", "tokens_thinking", "tokens_cached")}}


def shown_events(steps: list[dict], tool_trace: list[dict]) -> list[dict]:
    """Every event any tool showed, once, with the first step that showed it: RAG's `hits` for an agent."""
    ran = [x["step"] for x in steps for r in x["results"] if r["latency_s"] is not None]  # one per tool_trace row
    out = {}
    for step, rec in zip(ran, tool_trace, strict=True):
        res = rec["result"] or {}
        for h in [*res.get("hits", []), *res.get("events", [])]:
            out.setdefault(h["handle"], {k: h[k] for k in ("handle", "event_key", "start_s", "end_s", "phase", "text")} | {"step": step})
    return list(out.values())
