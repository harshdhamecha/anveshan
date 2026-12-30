"""get_timeline (Stage 5a, Part C): captioned events in time order, with coverage gaps.

Coverage. Every grid window of the video (Stage 1's windows table) is one of:
- captioned: stored, gate-kept, status ok (with events, or with none = "looked, nothing notable")
- failed: stored, gate-kept, captioning failed
- not captioned: skipped by the activity gate. On dev the window is stored with gate_kept = false; on test
  only kept windows were captioned, so the window has no row at all. Both mean the same.
A moment is covered if any captioned window covers it. Windows overlap by only 2 s, so one skipped 8 s
window between captioned ones still leaves a 4 s stretch nobody looked at. Uncovered stretches are merged and shown between the events, so the
planner never reads "no events" as "nothing happened" for a stretch nobody looked at.

Events are those of gate-kept windows overlapping the range, ordered by (window start, phase, event index),
with repeats of one event (same group_id, decision 0013) shown once as their earliest window's copy.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from itertools import pairwise

import polars as pl
from pydantic import BaseModel

from anveshan.caption.schema import PHASES
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import ToolUsageError
from anveshan.tools.render import event_line, plural, span, t, video_name
from anveshan.tools.schemas import TimelineArgs

EPS = 1e-6
KIND_TEXT = {"nothing": "[captioned, nothing notable]", "gate": "[not captioned: no activity detected]",
             "failed": "[not captioned: captioning failed]"}


@dataclass(frozen=True)
class GridWindow:
    window_idx: int
    start: float
    end: float


@dataclass(frozen=True)
class Stretch:
    start: float
    end: float
    kind: str  # events | nothing | failed | gate


def coverage(grid: list[GridWindow], stored: dict[int, tuple[str, bool]], with_events: set[int],
             t0: float, t1: float) -> list[Stretch]:
    """Classify [t0, t1] into merged stretches. stored: window_idx -> (status, gate_kept)."""
    cuts = sorted({t0, t1} | {x for w in grid for x in (w.start, w.end) if t0 < x < t1})
    out: list[Stretch] = []
    for a, b in pairwise(cuts):
        if b - a <= EPS:
            continue
        m = (a + b) / 2
        cover = [w for w in grid if w.start <= m < w.end]
        st = [stored.get(w.window_idx) for w in cover]
        captioned = [w for w, x in zip(cover, st, strict=True) if x is not None and x[1] and x[0] == "ok"]
        if captioned:
            kind = "events" if any(w.window_idx in with_events for w in captioned) else "nothing"
        elif any(x is not None and x[1] and x[0] != "ok" for x in st):
            kind = "failed"
        else:
            kind = "gate"
        if out and out[-1].kind == kind and abs(out[-1].end - a) <= EPS:
            out[-1] = Stretch(out[-1].start, b, kind)
        else:
            out.append(Stretch(a, b, kind))
    return out


class TimelineEvent(BaseModel):
    handle: str
    event_key: str
    window_idx: int
    start_s: float
    end_s: float
    phase: str
    text: str
    objects: list[str]
    anomaly: bool
    n_repeats: int


class TimelineGap(BaseModel):
    start_s: float
    end_s: float
    kind: str


class TimelineResult(BaseModel):
    video_id: str
    duration_s: float
    from_s: float
    to_s: float
    notes: list[str]
    n_events_total: int
    events: list[TimelineEvent]  # the shown ones
    gaps: list[TimelineGap]  # the shown ones

    def render(self, scoped: bool = False) -> str:
        lines = list(self.notes)
        shown = len(self.events)
        head = (f"timeline {video_name(self.video_id, scoped)} {span(self.from_s, self.to_s)} (video is {t(self.duration_s)} s long): "
                f"{plural(self.n_events_total, 'event')}")
        if shown < self.n_events_total:
            head += f", showing the first {shown}"
        lines.append(head)
        items = [(g.start_s, 0, KIND_TEXT[g.kind], g) for g in self.gaps]
        items += [(e.start_s, 1, None, e) for e in self.events]
        for start, _, txt, x in sorted(items, key=lambda r: (r[0], r[1])):
            if isinstance(x, TimelineGap):
                lines.append(f"{span(x.start_s, x.end_s)}  {txt}")
            else:
                lines.append(event_line(x.handle, x.start_s, x.end_s, x.phase, x.text, x.objects, x.anomaly,
                                        x.n_repeats))
        if shown < self.n_events_total:
            nxt = self.events[-1].start_s if self.events else self.from_s
            lines.append(f"{self.n_events_total - shown} more events after {t(nxt)} s are left out: call again with "
                         f"from_s={t(nxt)} for the rest, or narrow the range")
        if self.n_events_total == 0 and not self.gaps:
            lines.append("no captioned events in this range")
        return "\n".join(lines)


def grid_windows(ctx: ToolContext, video_id: str, duration: float) -> list[GridWindow]:
    """The video's caption grid: Stage 1's windows table, or (when it is missing, e.g. in tests) the same
    grid rebuilt from the duration."""
    from anveshan.ingest.windows import make_grid, windows_filename

    g = ctx.s.captioning.grid
    try:
        path = ctx.perception_dir(video_id) / windows_filename(g.length_s, g.stride_s)
    except ValueError:  # not in the video list (synthetic test videos)
        path = None
    if path is not None and path.exists():
        df = pl.read_parquet(path, columns=["window_idx", "start", "end"]).sort("window_idx")
        return [GridWindow(r[0], r[1], r[2]) for r in df.iter_rows()]
    return [GridWindow(i, a, b) for i, (a, b) in
            enumerate(make_grid(duration, g.length_s, g.stride_s, ctx.s.windows.min_window_s))]


def phase_rank(p: str) -> int:
    return PHASES.index(p) if p in PHASES else len(PHASES)


def load_timeline(ctx: ToolContext, video_id: str, duration: float, t0: float, t1: float):
    """(grid windows, stored windows, ordered collapsed events [[row, n_repeats]], windows with any event)
    for the range (sync)."""
    p = {"tag": ctx.caption_tag, "grid": ctx.grid, "v": video_id, "t0": t0, "t1": t1, "model": ctx.model_id,
         "ws": ctx.window_set}
    stored = {r[0]: (r[1], bool(r[2])) for r in ctx.conn.execute(
        "SELECT window_idx, status, gate_kept FROM windows WHERE caption_tag = %(tag)s AND grid = %(grid)s "
        "AND video_id = %(v)s", p).fetchall()}
    if ctx.window_set == "all":  # every stored window counts as looked at
        stored = {k: (s, True) for k, (s, _) in stored.items()}
    gate = "AND e.gate_kept" if ctx.window_set == "gated" else ""
    rows = ctx.conn.execute(
        "SELECT e.event_key, e.window_idx, e.event_idx, e.start_s, e.end_s, e.phase, e.text, e.objects, e.anomaly, "
        "g.group_id FROM events e LEFT JOIN event_groups g ON g.event_key = e.event_key AND g.model_id = %(model)s "
        "AND g.window_set = %(ws)s WHERE e.caption_tag = %(tag)s AND e.grid = %(grid)s AND e.video_id = %(v)s "
        f"{gate} AND e.end_s > %(t0)s AND e.start_s < %(t1)s", p).fetchall()
    rows.sort(key=lambda r: (r[3], phase_rank(r[5]), r[1], r[2]))
    first: dict[str, int] = {}
    events: list[list] = []
    for r in rows:
        gid = r[9] or r[0]
        if gid in first:
            events[first[gid]][1] += 1
            continue
        first[gid] = len(events)
        events.append([r, 0])
    return grid_windows(ctx, video_id, duration), stored, events, {r[1] for r in rows}


def timeline_events(ctx: ToolContext, events: list[list]) -> list[TimelineEvent]:
    """load_timeline's events with their handles."""
    return [TimelineEvent(handle=ctx.event_handle(r[0]), event_key=r[0], window_idx=r[1], start_s=r[3], end_s=r[4],
                          phase=r[5], text=r[6], objects=list(r[7]), anomaly=bool(r[8]), n_repeats=n)
            for r, n in events]


async def get_timeline(ctx: ToolContext, a: TimelineArgs) -> TimelineResult:
    v = ctx.video(a.video)
    dur, notes = v.duration_s, []
    if a.to_s <= a.from_s:
        raise ToolUsageError(f"to_s ({t(a.to_s)}) must be later than from_s ({t(a.from_s)})")
    if a.from_s >= dur:
        raise ToolUsageError(f"from_s={t(a.from_s)} is past the end; the video is {t(dur)} s long")
    t0, t1 = max(0.0, a.from_s), a.to_s
    if a.from_s < 0:
        notes.append("note: from_s was before the start of the video; using 0.0")
    if t1 > dur:
        notes.append(f"note: to_s={t(t1)} is past the end; the video is {t(dur)} s long, so using {t(dur)}")
        t1 = dur
    grid, stored, events, with_events = await asyncio.to_thread(load_timeline, ctx, v.video_id, dur, t0, t1)
    stretches = coverage(grid, stored, with_events, t0, t1)
    cap = ctx.s.tools.timeline.max_events
    shown = events[:cap]
    gaps = [TimelineGap(start_s=x.start, end_s=x.end, kind=x.kind) for x in stretches if x.kind != "events"]
    if len(events) > cap:  # only the gaps before the first left-out event
        gaps = [g for g in gaps if g.start_s < events[cap][0][3]]
    return TimelineResult(video_id=v.video_id, duration_s=dur, from_s=t0, to_s=t1, notes=notes,
                          n_events_total=len(events), events=timeline_events(ctx, shown), gaps=gaps)
