"""Shared text pieces of what the planner reads: seconds with one decimal, never mm:ss."""

from __future__ import annotations


def t(x: float) -> str:
    return f"{x:.1f}"


def span(a: float, b: float) -> str:
    return f"{a:.1f}–{b:.1f} s"


def video_name(video_id: str, scoped: bool) -> str:
    """How tool text names a video. When the context is fixed to one video the id is hidden: UCF-Crime ids name
    the crime (Abuse037_x264), so printing it would give away part of the answer."""
    return "this video" if scoped else video_id


def plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else (many or word + 's')}"


def event_line(handle: str, start: float, end: float, phase: str, text: str, objects: list[str], anomaly: bool,
               n_repeats: int, score: float | None = None, video_id: str | None = None) -> str:
    """One captioned event: `E3  52.0–60.0 s (late)  <who action, where>; objects: …  [anomaly] (+1 repeat)`."""
    line = f"{handle:<3} " + (f"{video_id}  " if video_id else "") + f"{span(start, end)} ({phase})  {text}"
    objs = [o for o in objects if o]
    if objs:
        line += "; objects: " + ", ".join(objs)
    if anomaly:
        line += "  [anomaly]"
    if n_repeats:
        line += f"  (+{plural(n_repeats, 'repeat')})"
    if score is not None:
        line += f"  [rel {score:.2f}]"
    return line
