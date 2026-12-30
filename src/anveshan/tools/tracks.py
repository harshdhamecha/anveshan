"""list_tracks (Stage 5a, Part E): who the tracker followed, for time boundaries rather than identity.

ByteTrack on 320x240 CCTV at 5 fps breaks one person into many short tracks (dev: median person track
2.0 s, 64% shorter than 4 s), and there is no re-identification to join them. So this tool does not
promise "everywhere this person appears". It gives what tracks are good for: when someone is first and
last seen (to 0.2 s, finer than an 8 s caption window), where in the frame, and how each track started and
ended:
- at a frame edge ("entered / exited (left edge)"): probably a real arrival or departure;
- mid-frame ("appeared / lost mid-frame"): usually an occlusion or a missed detection.

Fragment joining, without a model: a track and a later one of the same class are joined as "possibly the
same" when the second starts within join_gap_s of the first one's end and near where it ended (centres
within join_dist_frac of the frame diagonal). Each track links to at most one successor and one
predecessor, closest pairs first.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from itertools import pairwise

import polars as pl
from pydantic import BaseModel

from anveshan.tools.context import ToolContext
from anveshan.tools.errors import ToolUsageError
from anveshan.tools.render import plural, span, t, video_name
from anveshan.tools.schemas import TracksArgs
from anveshan.tools.zoom import load_detections

EPS = 1e-6
THIRDS = ("left", "centre", "right")


@dataclass(frozen=True)
class TrackInfo:
    track_id: int
    class_name: str
    first_t: float
    last_t: float
    first_box: tuple[float, float, float, float]
    last_box: tuple[float, float, float, float]

    @property
    def length(self) -> float:
        return self.last_t - self.first_t


def centre(b) -> tuple[float, float]:
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def third(b, w: int) -> str:
    return THIRDS[min(2, int(centre(b)[0] / (w / 3)))]


def edge(b, w: int, h: int, frac: float) -> str | None:
    """The frame edge a box touches (within frac of the frame), the closest one if several; else None."""
    margins = {"left": b[0], "right": w - b[2], "top": b[1], "bottom": h - b[3]}
    lim = {"left": frac * w, "right": frac * w, "top": frac * h, "bottom": frac * h}
    near = [(m, e) for e, m in margins.items() if m <= lim[e]]
    return min(near)[1] if near else None


def start_kind(tr: TrackInfo, w: int, h: int, frac: float, step_s: float) -> str:
    if tr.first_t <= step_s + EPS:
        return "present from the start of the video"
    e = edge(tr.first_box, w, h, frac)
    return f"entered ({e} edge)" if e else "appeared mid-frame"


def end_kind(tr: TrackInfo, w: int, h: int, frac: float, duration: float, step_s: float) -> str:
    if tr.last_t >= duration - 1.5 * step_s:
        return "still present at the end of the video"
    e = edge(tr.last_box, w, h, frac)
    return f"exited ({e} edge)" if e else "lost mid-frame"


def track_infos(dets: pl.DataFrame, tracks: list[tuple]) -> list[TrackInfo]:
    """tracks: rows (track_id, class_name, first_t, last_t); boxes from the detections of each track."""
    d = dets.filter(pl.col("track_id").is_not_null()).sort("track_id", "t")
    firsts = {r[0]: r[1:] for r in d.group_by("track_id", maintain_order=True).first().select(
        "track_id", "x1", "y1", "x2", "y2").iter_rows()}
    lasts = {r[0]: r[1:] for r in d.group_by("track_id", maintain_order=True).last().select(
        "track_id", "x1", "y1", "x2", "y2").iter_rows()}
    return [TrackInfo(int(tid), cls, float(a), float(b), tuple(firsts[tid]), tuple(lasts[tid]))
            for tid, cls, a, b in tracks if tid in firsts]


def join_chains(infos: list[TrackInfo], w: int, h: int, gap_s: float, dist_frac: float) -> list[list[TrackInfo]]:
    """Chains of tracks that are possibly the same object; singletons included. Ordered by first_t."""
    diag = math.hypot(w, h)
    cands = []
    for a in infos:
        for b in infos:
            if a is b or a.class_name != b.class_name:
                continue
            gap = b.first_t - a.last_t
            if not (EPS < gap <= gap_s + EPS):
                continue
            (ax, ay), (bx, by) = centre(a.last_box), centre(b.first_box)
            dist = math.hypot(ax - bx, ay - by) / diag
            if dist <= dist_frac + EPS:
                cands.append((gap / max(gap_s, EPS) + dist / max(dist_frac, EPS), a.track_id, b.track_id))
    nxt, prv = {}, {}
    for _, a, b in sorted(cands):
        if a not in nxt and b not in prv:
            nxt[a], prv[b] = b, a
    by_id = {x.track_id: x for x in infos}
    chains = []
    for x in sorted(infos, key=lambda i: (i.first_t, i.track_id)):
        if x.track_id in prv:
            continue
        chain = [x]
        while chain[-1].track_id in nxt:
            chain.append(by_id[nxt[chain[-1].track_id]])
        chains.append(chain)
    return chains


class TrackLine(BaseModel):
    handles: list[str]
    track_ids: list[int]
    class_name: str
    first_t: float
    last_t: float
    start_pos: str
    end_pos: str
    start_kind: str
    end_kind: str
    gaps_s: list[float]

    def render(self) -> str:
        h = "+".join(self.handles)
        line = f"{h:<8} {self.class_name:<10} {span(self.first_t, self.last_t)}  "
        if len(self.handles) > 1:
            g = ", ".join(t(x) for x in self.gaps_s)
            line += f"possibly the same ({len(self.handles)} parts, {plural(len(self.gaps_s), 'gap')} of {g} s); "
        return line + f"{self.start_kind} ({self.start_pos}) → {self.end_kind} ({self.end_pos})"


class TracksResult(BaseModel):
    video_id: str
    from_s: float
    to_s: float
    kind: str
    notes: list[str]
    n_total: int
    tracks: list[TrackLine]

    def render(self, scoped: bool = False) -> str:
        lines, video = list(self.notes), video_name(self.video_id, scoped)
        what = {"person": "person", "vehicle": "vehicle", "all": "person and vehicle"}[self.kind]
        if not self.tracks:
            lines.append(f"no {what} tracks in {video} {span(self.from_s, self.to_s)}. Small, dark or "
                         "partly hidden people can be missed by the detector[[zoom_in:: zoom_in can still look]].")
            return "\n".join(lines)
        head = f"{what} tracks in {video} {span(self.from_s, self.to_s)}: {self.n_total}"
        if len(self.tracks) < self.n_total:
            head += f", showing the {len(self.tracks)} longest (narrow the range for the rest)"
        lines.append(head)
        lines += [x.render() for x in self.tracks]
        return "\n".join(lines)


def classes_for(s, kind: str) -> list[str]:
    c = s.tools.tracks
    return {"person": c.person_classes, "vehicle": c.vehicle_classes,
            "all": c.person_classes + c.vehicle_classes}[kind]


def video_chains(ctx: ToolContext, video_id: str, classes: list[str]) -> tuple[list[list[TrackInfo]], int, int]:
    """Every joined chain of the video for these classes (sync), and the frame size."""
    rows = ctx.conn.execute("SELECT track_id, class_name, first_t, last_t FROM tracks WHERE video_id = %s "
                            "AND class_name = ANY(%s) ORDER BY first_t, track_id", (video_id, classes)).fetchall()
    dets = load_detections(str(ctx.perception_dir(video_id) / "detections.parquet"))
    w, h = ctx.frame_size(video_id)
    c = ctx.s.tools.tracks
    return join_chains(track_infos(dets, rows), w, h, c.join_gap_s, c.join_dist_frac), w, h


async def list_tracks(ctx: ToolContext, a: TracksArgs) -> TracksResult:
    v = ctx.video(a.video)
    kind = a.kind or "person"
    if a.to_s <= a.from_s:
        raise ToolUsageError(f"to_s ({t(a.to_s)}) must be later than from_s ({t(a.from_s)})")
    if a.from_s >= v.duration_s:
        raise ToolUsageError(f"from_s={t(a.from_s)} is past the end; the video is {t(v.duration_s)} s long")
    notes = []
    t0, t1 = max(0.0, a.from_s), min(a.to_s, v.duration_s)
    if a.to_s > v.duration_s:
        notes.append(f"note: to_s={t(a.to_s)} is past the end; the video is {t(v.duration_s)} s long, so using "
                     f"{t(v.duration_s)}")
    chains, w, h = await asyncio.to_thread(video_chains, ctx, v.video_id, classes_for(ctx.s, kind))
    c = ctx.s.tools.tracks
    step = 1 / ctx.s.perception.sample_fps
    keep = [ch for ch in chains if ch[0].first_t <= t1 + EPS and ch[-1].last_t >= t0 - EPS
            and (len(ch) > 1 or ch[0].length >= c.min_len_s - EPS)]
    shown = sorted(sorted(keep, key=lambda ch: -(ch[-1].last_t - ch[0].first_t))[:c.max_tracks],
                   key=lambda ch: (ch[0].first_t, ch[0].track_id))
    lines = [TrackLine(handles=[ctx.track_handle(v.video_id, x.track_id) for x in ch],
                       track_ids=[x.track_id for x in ch], class_name=ch[0].class_name, first_t=ch[0].first_t,
                       last_t=ch[-1].last_t, start_pos=third(ch[0].first_box, w), end_pos=third(ch[-1].last_box, w),
                       start_kind=start_kind(ch[0], w, h, c.edge_frac, step),
                       end_kind=end_kind(ch[-1], w, h, c.edge_frac, v.duration_s, step),
                       gaps_s=[round(b.first_t - a_.last_t, 3) for a_, b in pairwise(ch)])
             for ch in shown]
    return TracksResult(video_id=v.video_id, from_s=t0, to_s=t1, kind=kind, notes=notes, n_total=len(keep), tracks=lines)
