"""The all-captions baseline (Stage 7b, step B): no search. The model reads every caption of the video, in time order.

It is a control for the short eval videos, not a design for real footage: it shows how much of RAG's loss comes from
only seeing ten captions. Same events as get_timeline (gate-kept windows, repeats shown once), same answer format,
checks and retry as RAG.
"""

from __future__ import annotations

import asyncio

from langchain_core.language_models import BaseChatModel

from anveshan.agent.models import structured
from anveshan.agent.rag import Rag
from anveshan.tools.context import ToolContext
from anveshan.tools.prompts import load_system_user
from anveshan.tools.render import event_line
from anveshan.tools.timeline import TimelineEvent, load_timeline, timeline_events

CHARS_PER_TOKEN = 4  # rough, only for the size check


class AllCaptions(Rag):
    source = "all_captions"

    def __init__(self, s, planner: str, llm: BaseChatModel):
        self.s, self.planner = s, planner
        self.prompt = load_system_user("all_captions", s.all_captions.prompt_version)
        self.llm = structured(s, planner, llm)

    async def _captions(self, question: str, ctx: ToolContext) -> list[TimelineEvent]:
        v = ctx.video(None)
        _, _, events, _ = await asyncio.to_thread(load_timeline, ctx, v.video_id, v.duration_s, 0.0, v.duration_s)
        out = timeline_events(ctx, events)
        tokens = sum(map(len, self.caption_lines(out))) // CHARS_PER_TOKEN
        if tokens > (cap := self.s.all_captions.max_caption_tokens):
            raise ValueError(f"{v.video_id} has about {tokens} tokens of captions; all_captions.max_caption_tokens is {cap}")
        return out

    def caption_lines(self, hits: list[TimelineEvent]) -> list[str]:
        return [event_line(e.handle, e.start_s, e.end_s, e.phase, e.text, e.objects, e.anomaly, e.n_repeats) for e in hits]
