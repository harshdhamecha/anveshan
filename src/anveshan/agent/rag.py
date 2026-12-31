"""The plain-RAG baseline (Stage 7a): one search, one LLM call, one structured answer.

The search is the agent's own `search_events` (gated windows, reranked, top rag.k) with the question
exactly as written. The model sees the captions, the video's length and the question. It never sees the video
id, because UCF-Crime ids name the crime (Vandalism036_x264).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import langsmith
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from anveshan.agent.answer import Answer, InvalidAnswer, parse_answer
from anveshan.agent.models import only_yes_no, planner_cost_usd, structured
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError, infra_exceptions
from anveshan.tools.prompts import SystemUserPrompt, load_system_user
from anveshan.tools.render import event_line, t
from anveshan.tools.schemas import SearchArgs
from anveshan.tools.search import SearchHitOut, search_events

PHASES = ("early", "middle", "late")
ATTEMPTS = 2  # the first answer, and one retry that says what was wrong with it


@dataclass
class Outcome:
    """What a system (RAG now, the agent in 7b) returns for one question."""

    answer: Answer | None  # None: no valid answer
    trace: dict = field(default_factory=dict)


def llm_exceptions() -> tuple[type[BaseException], ...]:
    from langchain_google_genai._common import GoogleGenerativeAIError

    return (*infra_exceptions(), GoogleGenerativeAIError)


class Rag:
    """Also the base of the all-captions baseline, which only changes where the captions come from and the prompt."""

    source = "search_events"  # the name of the first step in LangSmith

    def __init__(self, s, planner: str, llm: BaseChatModel, prompt: SystemUserPrompt | None = None,
                 saved_hits: dict[tuple[str, str], list[dict]] | None = None):
        """saved_hits: (video id, question) -> an earlier run's search results, used instead of searching."""
        self.s, self.planner, self.saved_hits = s, planner, saved_hits
        self.prompt = prompt or load_system_user("rag", s.rag.prompt_version)
        if ("best match first" in self.prompt.system) == (s.rag.caption_order == "time"):
            raise ValueError(f"the prompt describes another caption order than rag.caption_order: {s.rag.caption_order}")
        self._hold_to_format(llm)

    def _hold_to_format(self, llm: BaseChatModel) -> None:
        self.llm = structured(self.s, self.planner, llm)
        strict = self.s.models.planner[self.planner].strict_yes_no
        self.yes_no_llm = structured(self.s, self.planner, llm, yes_no_only=True) if strict else None

    def caption_lines(self, hits: list[SearchHitOut]) -> list[str]:
        by_time = self.s.rag.caption_order == "time"
        ranked = list(enumerate(hits, 1))
        if by_time:
            ranked.sort(key=lambda x: (x[1].start_s, PHASES.index(x[1].phase) if x[1].phase in PHASES else 0, x[0]))
        return [event_line(h.handle, h.start_s, h.end_s, h.phase, h.text, h.objects, h.anomaly, h.n_repeats)
                + (f" (match {rank})" if by_time else "") for rank, h in ranked]

    def messages(self, question: str, hits: list, duration_s: float) -> list:
        user = self.prompt.user.format(duration=t(duration_s), captions="\n".join(self.caption_lines(hits)) or "(no captions)",
                                       question=question)
        return [SystemMessage(self.prompt.system), HumanMessage(user)]

    async def __call__(self, question: str, ctx: ToolContext) -> Outcome:
        calls: list[dict] = []
        try:
            return await self._answer(question, ctx, calls)
        except llm_exceptions() as e:
            err = InfraError(f"{type(e).__name__}: {e}")
            err.cost_usd = sum(c["cost_usd"] for c in calls)  # calls before the failure were paid for
            raise err from e

    async def _captions(self, question: str, ctx: ToolContext) -> list:
        if self.saved_hits is None:
            return (await search_events(ctx, SearchArgs(query=question, k=self.s.rag.k))).hits
        video = ctx.video(None).video_id
        return [SearchHitOut(**h, video_id=video) for h in self.saved_hits[video, question]]

    async def _answer(self, question: str, ctx: ToolContext, calls: list[dict]) -> Outcome:
        t0 = time.perf_counter()
        with langsmith.trace(self.source, run_type="retriever", inputs={"query": question}) as run:
            hits = await self._captions(question, ctx)
            dumped = [h.model_dump(mode="json", exclude={"video_id"}) for h in hits]
            run.end(outputs={"hits": dumped})
        duration = ctx.video(None).duration_s
        msgs = self.messages(question, hits, duration)
        trace = {"question": question, "hits": dumped, "search_latency_s": round(time.perf_counter() - t0, 3),
                 "messages": [{"role": m.type, "text": m.content} for m in msgs], "calls": calls}
        answer, llm = None, self.yes_no_llm if only_yes_no(self.s, self.planner, question) else self.llm
        for _ in range(ATTEMPTS):
            t1 = time.perf_counter()
            out = await llm.ainvoke(msgs)
            raw: AIMessage = out["raw"]
            usage = raw.usage_metadata or {}
            tin, tout = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
            call = {"reply": raw.text, "finish_reason": raw.response_metadata.get("finish_reason"), "error": None,
                    "tokens_in": tin, "tokens_out": tout,
                    "tokens_thinking": (usage.get("output_token_details") or {}).get("reasoning", 0),
                    "cost_usd": planner_cost_usd(self.s, self.planner, tin, tout),
                    "latency_s": round(time.perf_counter() - t1, 3)}
            trace["calls"].append(call)
            try:
                answer = parse_answer(out["parsed"], duration_s=duration, handles={h.handle for h in hits})
                break
            except InvalidAnswer as e:
                call["error"] = str(e)
                msgs = [*msgs, *([raw] if raw.text.strip() else []),
                        HumanMessage(f"That answer is not valid: {e}. Answer the question again in the required format.")]
        trace |= {"answer": answer.model_dump() if answer else None, "retries": len(trace["calls"]) - 1,
                  "latency_s": round(time.perf_counter() - t0, 3),
                  **{k: sum(c[k] for c in trace["calls"]) for k in ("tokens_in", "tokens_out", "tokens_thinking", "cost_usd")}}
        return Outcome(answer, trace)
