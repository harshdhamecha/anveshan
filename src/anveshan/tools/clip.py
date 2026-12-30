"""cut_clip (Stage 5a, Part F): save an evidence clip for a person to watch. MCP and API only.

    ffmpeg -ss <start> -i <video> -t <duration> -an -c:v libx264 -pix_fmt yuv420p -crf <crf> -movflags +faststart

Why re-encode: H.264 frames mostly depend on earlier frames, back to the last keyframe (often seconds
apart in CCTV). Stream copy (`-c copy`) can only start a file on a keyframe, so a clip asked for at 52.0 s
might really start at 48.3 s. With `-ss` *before* `-i` and re-encoding, ffmpeg seeks to the keyframe before
52.0 s, decodes from there and drops the frames before 52.0 s, so the clip starts on the requested frame.
yuv420p + faststart (the index at the front of the file) make it play and stream in any browser.

Output: paths.evidence_clips/<video>/<start>_<end>.mp4 with millisecond times, written to a temp name and
renamed; an existing file is returned as is.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path

import av
from pydantic import BaseModel

from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError, ToolUsageError
from anveshan.tools.render import span, t, video_name
from anveshan.tools.schemas import ClipArgs


class ClipResult(BaseModel):
    video_id: str
    start_s: float
    end_s: float
    duration_s: float
    path: str
    notes: list[str]
    reused: bool

    def render(self, scoped: bool = False) -> str:
        line = f"clip of {video_name(self.video_id, scoped)} {span(self.start_s, self.end_s)} ({t(self.duration_s)} s) saved: {self.path}"
        return "\n".join([*self.notes, line])


def clip_path(root: Path, video_id: str, start: float, end: float) -> Path:
    return root / video_id / f"{start:.3f}_{end:.3f}.mp4"


def probe_duration(path: Path) -> float:
    """Frames x frame duration of the clip's video stream (exact for a constant-rate encode)."""
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        n = st.frames or sum(1 for _ in c.decode(st))
        rate = float(st.average_rate or st.guessed_rate)
    return n / rate


def cut(ffmpeg: str, src: Path, dst: Path, start: float, end: float, crf: int, preset: str) -> None:
    exe = shutil.which(ffmpeg)
    if exe is None:
        raise InfraError(f"ffmpeg not found ({ffmpeg!r}); install it or set tools.clip.ffmpeg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp-{os.getpid()}.mp4")
    cmd = [exe, "-nostdin", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(src), "-t",
           f"{end - start:.3f}", "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise InfraError(f"ffmpeg failed on {src.name} {span(start, end)}: {r.stderr.strip()[:300]}")
    tmp.replace(dst)


async def cut_clip(ctx: ToolContext, a: ClipArgs) -> ClipResult:
    v = ctx.video(a.video)
    c = ctx.s.tools.clip
    if a.to_s <= a.from_s:
        raise ToolUsageError(f"to_s ({t(a.to_s)}) must be later than from_s ({t(a.from_s)})")
    if a.from_s >= v.duration_s:
        raise ToolUsageError(f"from_s={t(a.from_s)} is past the end; the video is {t(v.duration_s)} s long")
    notes = []
    start, end = max(0.0, a.from_s - c.pad_s), min(v.duration_s, a.to_s + c.pad_s)
    if end - start > c.max_len_s:
        end = start + c.max_len_s
        notes.append(f"note: clips are at most {c.max_len_s:g} s; cut at {t(end)} s")
    dst = clip_path(ctx.s.paths.evidence_clips, v.video_id, start, end)
    reused = dst.exists()
    if not reused:
        await asyncio.to_thread(cut, c.ffmpeg, ctx.video_path(v.video_id), dst, start, end, c.crf, c.preset)
    return ClipResult(video_id=v.video_id, start_s=start, end_s=end, duration_s=probe_duration(dst), path=str(dst),
                      notes=notes, reused=reused)
