"""The agent's limits and guardrails (Stage 7b, Part D3), as LangChain middleware.

LangChain runs the loop: planner -> tools -> planner -> … These two classes sit around its two halves:

- PlannerGuard, around every planner call: the step and token limits, the forced last answer, the check of the answer
  with one retry, and the trace of the step.
- ToolGuard, around every tool call: one at a time in the order asked, and no second run of the same call.

`Run` is what one question has done so far. It is shared by both and becomes the question's trace.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

from anveshan.agent.answer import Answer, InvalidAnswer, parse_answer
from anveshan.config import AgentSettings
from anveshan.tools.context import ToolContext
from anveshan.tools.registry import tool_specs

LAST_STEP = "This is your last step. Answer from what you have seen."
CHARS_PER_TOKEN = 4  # rough: only to guess the size of the next call before it is sent
NO_ANSWER = object()  # ends LangChain's loop when the planner gave no valid answer twice


@dataclass
class Run:
    ctx: ToolContext
    cfg: AgentSettings
    duration_s: float
    price: Callable[[int, int], float]  # tokens in, tokens out -> USD
    steps: list[dict] = field(default_factory=list)
    answer: Answer | None = None
    forced: str | None = None  # step_limit | token_limit
    n_invalid: int = 0
    seen: dict[str, int] = field(default_factory=dict)  # call -> the step that ran it
    order: list[str] = field(default_factory=list)  # ids of the current step's tool calls, as asked
    done: dict[str, asyncio.Event] = field(default_factory=dict)  # tool call id -> it has finished

    def handles(self) -> set[str]:
        return {h for group in self.ctx.handles().values() for h in group}

    def limit(self, messages: list) -> str | None:
        """Which limit makes the next planner call the last one."""
        if len(self.steps) + 1 >= self.cfg.max_steps:
            return "step_limit"
        if not self.steps:
            return None
        last = max((i for i, m in enumerate(messages) if isinstance(m, AIMessage)), default=-1)  # none: an empty first reply
        new = sum(len(str(m.content)) for m in messages[last + 1:]) // CHARS_PER_TOKEN
        following = self.steps[-1]["tokens_in"] + self.steps[-1]["tokens_out"] + new
        if sum(x["tokens_in"] for x in self.steps) + following > self.cfg.max_input_tokens:
            return "token_limit"
        return None

    @property
    def stop_reason(self) -> str:
        return "invalid" if self.answer is None else self.forced or "answered"

    @property
    def planner_cost(self) -> float:
        return sum(x["cost_usd"] for x in self.steps)

    @property
    def vision_cost(self) -> float:
        return sum(r["cost_usd"] or 0 for r in self.ctx.trace)


class PlannerGuard(AgentMiddleware):
    def __init__(self, run: Run, answer_tool: str):
        super().__init__()
        self.run, self.answer_tool = run, answer_tool

    async def awrap_model_call(self, request, handler):
        run, new = self.run, []  # new: the messages this node adds to the history
        while True:
            history = [*request.messages, *new]
            run.forced = run.forced or run.limit(history)
            if run.forced:  # without other tools, the planner can only answer
                asked = request.override(messages=[*history, HumanMessage(LAST_STEP)], tools=[])
            else:
                asked = request.override(messages=history)
            t0 = time.perf_counter()
            reply = next(m for m in (await handler(asked)).result if isinstance(m, AIMessage))
            step = self._record(reply, time.perf_counter() - t0)
            calls = reply.tool_calls
            if calls and not run.forced and all(c["name"] != self.answer_tool for c in calls):
                return ModelResponse(result=[*new, reply])  # LangChain runs the tools and comes back
            try:
                run.answer = self._check(calls)
            except InvalidAnswer as e:
                step["error"] = str(e)
                run.n_invalid += 1
                problem = f"That answer is not valid: {e}. Answer the question again in the required format."
            else:
                problem = "answer received"
            if calls:  # every call needs a reply; tools asked for beside an answer don't run
                new += [reply, *(ToolMessage(problem if c["name"] == self.answer_tool else "not run: only the answer counts now",
                                             tool_call_id=c["id"], name=c["name"]) for c in calls)]
            else:
                new += [*([reply] if reply.text.strip() else []), HumanMessage(problem)]
            if run.answer or run.n_invalid > 1:
                return ModelResponse(result=new, structured_response=run.answer or NO_ANSWER)

    def _check(self, calls: list[dict]) -> Answer:
        answers = [c["args"] for c in calls if c["name"] == self.answer_tool]
        if len(answers) != 1:
            raise InvalidAnswer(f"call {self.answer_tool} exactly once")
        args = answers[0]
        if isinstance(cited := args.get("evidence"), list):  # list_tracks shows joined tracks as one handle, T2+T3
            args = args | {"evidence": [h.strip() for x in cited for h in (x.split("+") if isinstance(x, str) else [str(x)])]}
        return parse_answer(args, duration_s=self.run.duration_s, handles=self.run.handles())

    def _record(self, reply: AIMessage, latency_s: float) -> dict:
        u = reply.usage_metadata or {}
        tin, tout = u.get("input_tokens", 0), u.get("output_tokens", 0)
        step = {"step": len(self.run.steps) + 1, "forced": self.run.forced, "text": reply.text,
                "calls": [{"name": c["name"], "args": c["args"]} for c in reply.tool_calls],
                "finish_reason": reply.response_metadata.get("finish_reason"), "error": None, "tokens_in": tin,
                "tokens_out": tout, "tokens_thinking": (u.get("output_token_details") or {}).get("reasoning", 0),
                "tokens_cached": (u.get("input_token_details") or {}).get("cache_read", 0),
                "cost_usd": self.run.price(tin, tout), "latency_s": round(latency_s, 3), "results": []}
        self.run.steps.append(step)
        self.run.done |= {c["id"]: asyncio.Event() for c in reply.tool_calls}
        self.run.order = [c["id"] for c in reply.tool_calls]
        return step


class ToolGuard(AgentMiddleware):
    """A ToolContext has one database connection, one step counter and one frame budget, and LangChain starts all tool
    calls of a step at the same time. So each call waits for the one asked before it."""

    def __init__(self, run: Run):
        super().__init__()
        self.run = run

    async def awrap_tool_call(self, request, handler):
        run, call = self.run, request.tool_call
        if i := run.order.index(call["id"]):
            await run.done[run.order[i - 1]].wait()
        step, n = run.steps[-1], len(run.ctx.trace)
        key = same_call(call["name"], call["args"])
        if first := run.seen.get(key):
            out = ToolMessage(f"you already have this result: see step {first}", tool_call_id=call["id"], name=call["name"])
        else:
            out = await handler(request)  # an InfraError passes through and ends the question
        rec = run.ctx.trace[n] if len(run.ctx.trace) > n else {}  # nothing: a repeated call, or a tool that doesn't exist
        if rec.get("error_kind") != "model_output":  # a bad reply of the vision model is worth another try
            run.seen.setdefault(key, step["step"])
        step["results"].append(
            {"tool": call["name"], "args": call["args"], "text": out.content, "repeat_of": first,
             "error_kind": rec.get("error_kind") or (None if rec or first else "usage"),
             **{k: rec.get(k) for k in ("latency_s", "tokens_in", "tokens_out", "cost_usd", "cached")}})
        run.done[call["id"]].set()
        return out


def same_call(name: str, args: dict) -> str:
    """The call after validation, so {"from_s": 1} and {"from_s": 1.0, "video": null} are the same."""
    spec = tool_specs().get(name)
    try:
        args = spec.args.model_validate(args).model_dump() if spec else args
    except ValidationError:
        pass
    return json.dumps([name, args], sort_keys=True, default=str)
