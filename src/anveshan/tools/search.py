"""search_events (Stage 5a, Part B): the Stage 4 search, as the planner sees it.

`search_hits` is the single code path from a query to ranked events: it calls index.search.search with the
context's caption set, the gate-kept window set, groups collapsed, the default embedding model and the
reranker (decision 0015). The tool and the Stage 7 RAG baseline both call it, so the two can't drift apart.

Time filters (decided in Stage 5a): `after=t` keeps events whose window *ends* after t, `before=t` events
whose window *starts* before t. Windows overlap by 2 s, so an event from the window containing t can
appear; the tool description says so.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel

from anveshan.index import search as S
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import ToolUsageError
from anveshan.tools.render import event_line, plural, t, video_name
from anveshan.tools.schemas import SearchArgs

FAR = 1e9  # an open end of the time filter


class SearchHitOut(BaseModel):
    handle: str
    event_key: str
    video_id: str
    start_s: float
    end_s: float
    phase: str
    text: str
    objects: list[str]
    anomaly: bool
    n_repeats: int
    similarity: float
    rerank_score: float | None


class SearchResult(BaseModel):
    query: str
    video_id: str | None
    after: float | None
    before: float | None
    k: int
    notes: list[str]
    show_score: bool
    hits: list[SearchHitOut]

    def render(self, scoped: bool = False) -> str:
        where = video_name(self.video_id, scoped) if self.video_id else "all videos"
        filt = []
        if self.after is not None:
            filt.append(f"window ends after {t(self.after)} s")
        if self.before is not None:
            filt.append(f"window starts before {t(self.before)} s")
        scope = f" ({', '.join(filt)})" if filt else ""
        lines = [f"{n}" for n in self.notes]
        if not self.hits:
            lines.append(f'search "{self.query}" in {where}{scope}: no captioned events in this range. Widen the '
                         "time range, or use get_timeline to see which stretches were never captioned.")
            return "\n".join(lines)
        lines.append(f'search "{self.query}" in {where}{scope}: {plural(len(self.hits), "result")}, best first')
        for h in self.hits:
            lines.append(event_line(h.handle, h.start_s, h.end_s, h.phase, h.text, h.objects, h.anomaly, h.n_repeats,
                                    h.rerank_score if self.show_score else None,
                                    h.video_id if self.video_id is None else None))
        return "\n".join(lines)


def search_hits(conn, s, embedder, reranker, caption_tag: str, query: str, *, video_id: str | None,
                after: float | None, before: float | None, k: int, window_set: str = "gated") -> list[S.Hit]:
    """The ranked, collapsed hits for a query (sync). The tool and the RAG baseline both call this."""
    t_range = None
    if after is not None or before is not None:
        t_range = (after if after is not None else -FAR, before if before is not None else FAR)
    qv = embedder.query_vector(query)
    return S.search(conn, s, qv, caption_tag=caption_tag, video_id=video_id, t_range=t_range,
                    window_set=window_set, k=k, collapse=True, reranker=reranker, query_text=query)


def event_details(conn, keys: list[str]) -> dict[str, dict]:
    rows = conn.execute("SELECT event_key, phase, objects, anomaly FROM events WHERE event_key = ANY(%s)",
                        (keys,)).fetchall()
    return {r[0]: {"phase": r[1], "objects": list(r[2]), "anomaly": bool(r[3])} for r in rows}


def _check_args(ctx: ToolContext, a: SearchArgs) -> tuple[str | None, int, list[str]]:
    cfg, notes = ctx.s.tools.search, []
    video = ctx.video(a.video).video_id if (ctx.video_id or a.video) else None
    if video is None and ctx.surface == "agent":
        raise ToolUsageError("say which video: pass video=<video id>")
    k = cfg.k if a.k is None else a.k
    if k < 1:
        raise ToolUsageError(f"k must be at least 1 (default {cfg.k})")
    if k > cfg.max_k:
        notes.append(f"note: k={k} is above the maximum; showing {cfg.max_k}")
        k = cfg.max_k
    if video is not None:
        dur = ctx.video(video).duration_s
        if a.after is not None and a.after >= dur:
            raise ToolUsageError(f"after={t(a.after)} is at or past the end; the video is {t(dur)} s long")
    if a.before is not None and a.before <= 0:
        raise ToolUsageError(f"before={t(a.before)} is at or before the start of the video; use a later time")
    if a.after is not None and a.before is not None and a.before <= a.after:
        raise ToolUsageError(f"before ({t(a.before)}) must be later than after ({t(a.after)})")
    return video, k, notes


async def search_events(ctx: ToolContext, a: SearchArgs) -> SearchResult:
    video, k, notes = _check_args(ctx, a)

    def run():
        hits = search_hits(ctx.conn, ctx.s, ctx.embedder, ctx.reranker, ctx.caption_tag, a.query, video_id=video,
                           after=a.after, before=a.before, k=k, window_set=ctx.window_set)
        return hits, event_details(ctx.conn, [h.event_key for h in hits])

    hits, det = await asyncio.to_thread(run)
    out = [SearchHitOut(handle=ctx.event_handle(h.event_key), event_key=h.event_key, video_id=h.video_id,
                        start_s=h.start_s, end_s=h.end_s, text=h.text, n_repeats=h.n_collapsed, similarity=h.score,
                        rerank_score=h.rerank_score, **det[h.event_key]) for h in hits]
    return SearchResult(query=a.query, video_id=video, after=a.after, before=a.before, k=k, notes=notes,
                        show_score=ctx.s.tools.search.show_score, hits=out)
