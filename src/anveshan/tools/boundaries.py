"""find_boundaries (Stage 7b, Part C): from when to when is this action seen?

zoom_in answers "is this happening?"; this tool answers "from when to when?". The vision model is never asked for
seconds. It gets numbered frames and says in which one the action is first and last seen; we chose the frames, so
our code knows the time of each (docs/concepts/finding-exact-times.md).

Frames. The range is cut into n equal slices, n = frames_for(span), with one frame from the middle of each. The start is
where slice `first` begins and the end is where slice `last` ends: 0-36 s, 32 frames, first 3, last 15 -> 2.25-16.875 s.

Two ways to show them (tools.boundaries.frame_style):
- strip: a clip, with the frame number on a strip added *below* the picture, so nothing in the small frame is covered;
- labelled: separate pictures, each with the text "Frame 13" before it (Gemini only).

Whether the action is cut off by the range is decided here, not by the model: seen in the first or last frame means it may
go on outside, unless the range already touches that end of the video.

The model gets the action and the frames, never the question, a caption or a first guess: it would tend to agree with
them. The budget is zoom_in's: each call charges its frames, a cached one too. Replies are cached under
paths.zoom_cache/boundaries/<model tag>/<video>/<key>.json.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from anveshan.caption.clips import encode_frames, resize_frames
from anveshan.ingest.runlog import write_json_atomic
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import ToolModelError
from anveshan.tools.frames import budget_line, frames_for
from anveshan.tools.prompts import load_system_user
from anveshan.tools.render import span, t
from anveshan.tools.schemas import BoundariesArgs, inline_schema
from anveshan.tools.zoom import (
    ask_checked,
    check_budget,
    gemini_cost,
    plan_span,
    sample_span,
)

SCHEMA_VERSION = 1
FRAMES_VERSION = 1  # bump if sampling, the strip or the encoding changes
EPS = 1e-6
NUMBERING = {"strip": "Each frame's number is on the white strip below the picture.",
             "labelled": "Each frame's number is in the text before the picture."}


class BoundaryReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence: str
    visible: Literal["yes", "no", "unclear"]
    first_frame: int | None
    last_frame: int | None


REPLY_SCHEMA = inline_schema(BoundaryReply)


def parse_reply(text: str, n: int) -> BoundaryReply:
    """The checks a JSON schema can't make. Raises ValueError."""
    r = BoundaryReply.model_validate_json(text)
    frames = (r.first_frame, r.last_frame)
    if r.visible != "yes":
        if frames != (None, None):
            raise ValueError(f"visible is {r.visible}, but frames were given")
    elif None in frames:
        raise ValueError("visible is yes, but a frame is missing")
    elif not 1 <= r.first_frame <= r.last_frame <= n:
        raise ValueError(f"frames {r.first_frame} to {r.last_frame} are not in order within 1 to {n}")
    return r


def frames_to_times(start: float, end: float, n: int, first: int, last: int) -> tuple[float, float]:
    step = (end - start) / n
    return start + (first - 1) * step, start + last * step


# ---------------------------------------------------------------- frames


def add_strip(img: np.ndarray, number: int, height: int) -> np.ndarray:
    """The picture, untouched, with a white strip under it that shows the frame number."""
    import cv2

    h, w = img.shape[:2]
    height += (h + height) % 2  # an even total: the encoder would otherwise cut off the last row
    strip = np.full((height, w, 3), 255, np.uint8)
    font, text = cv2.FONT_HERSHEY_SIMPLEX, str(number)
    scale = 0.75 * height / cv2.getTextSize(text, font, 1.0, 2)[0][1]
    thick = max(2, round(height / 12))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    cv2.putText(strip, text, ((w - tw) // 2, (height + th) // 2), font, scale, (0, 0, 0), thick, cv2.LINE_AA)
    return np.vstack([img, strip])


@dataclass(frozen=True)
class Look:
    """One set of frames: everything that decides what the model sees."""

    video_id: str
    video_sha256: str
    start: float
    end: float
    n: int
    style: str
    upscale: float
    interpolation: str
    strip_px: int
    crf: int
    jpeg_quality: int
    fixed_fps: float | None  # Qwen: the server's own rate; None: the sampling rate, so Gemini keeps every frame

    @property
    def fps(self) -> float:
        return self.fixed_fps or self.n / (self.end - self.start)

    def inputs(self) -> dict:
        out = {"frames_version": FRAMES_VERSION, "video_sha256": self.video_sha256, "start": round(self.start, 4),
               "end": round(self.end, 4), "n": self.n, "style": self.style, "upscale": self.upscale,
               "interpolation": self.interpolation}
        if self.style == "strip":
            return out | {"strip_px": self.strip_px, "crf": self.crf, "fps": round(self.fps, 6)}
        return out | {"jpeg_quality": self.jpeg_quality}


def _sha(x: dict) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


_LOCK = threading.Lock()  # two looks at the same frames must not write one clip at the same time


def strip_clip(look: Look, video_path: Path, root: Path) -> Path:
    path = root / "clips" / look.video_id / f"b-{_sha(look.inputs())}.mp4"
    with _LOCK:
        if not path.exists():
            imgs = resize_frames(sample_span(video_path, look.start, look.end, look.n)[0], look.upscale, look.interpolation)
            px = round(look.strip_px * look.upscale)
            encode_frames([add_strip(im, i, px) for i, im in enumerate(imgs, 1)], look.fps, path, look.crf)
    return path


def labelled_frames(look: Look, video_path: Path) -> list[tuple[str, bytes]]:
    import cv2

    imgs = resize_frames(sample_span(video_path, look.start, look.end, look.n)[0], look.upscale, look.interpolation)
    return [(f"Frame {i}", cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, look.jpeg_quality])[1].tobytes())
            for i, im in enumerate(imgs, 1)]


# ---------------------------------------------------------------- the tool


class BoundariesResult(BaseModel):
    handle: str
    video_id: str
    start_s: float
    end_s: float
    n_frames: int
    action: str
    visible: str
    first_frame: int | None
    last_frame: int | None
    seen_from_s: float | None
    seen_to_s: float | None
    starts_before: bool  # seen in the first frame, and the video has more before it
    ends_after: bool
    evidence: str
    notes: list[str]
    budget: str
    clip_path: str | None
    usage: dict

    def render(self, scoped: bool = False) -> str:
        where = "" if scoped else f"{self.video_id} "
        lines = [*self.notes,
                 f"{self.handle}  {where}{span(self.start_s, self.end_s)}, whole frame, {self.n_frames} frames: \"{self.action}\""]
        if self.visible == "yes":
            step = (self.end_s - self.start_s) / self.n_frames
            lines.append(f"seen from {t(self.seen_from_s)} to {t(self.seen_to_s)} s (precise to about {t(step)} s)")
        else:
            lines.append({"no": "not seen in this range",
                          "unclear": "unclear: the frames don't show whether it happens"}[self.visible])
        lines.append(f"evidence: {self.evidence}")
        if self.starts_before:
            lines.append(f"it is already going on at {t(self.start_s)} s; look earlier to find its start")
        if self.ends_after:
            lines.append(f"it is still going on at {t(self.end_s)} s; look later to find its end")
        return "\n".join([*lines, self.budget])


async def find_boundaries(ctx: ToolContext, a: BoundariesArgs) -> BoundariesResult:
    s, b = ctx.s, ctx.s.tools.boundaries
    v = ctx.video(a.video)
    start, end, notes = plan_span(a.from_s, a.to_s, v.duration_s, b, "find_boundaries",
                                  "For something longer, look at its start and its end separately")
    n = frames_for(end - start, b.max_frames, b.max_fps)
    check_budget(ctx, n, b)
    gemini = ctx.vision == "gemini"
    if b.frame_style == "labelled" and not gemini:
        raise ValueError("tools.boundaries.frame_style labelled needs the gemini vision model")
    look = Look(v.video_id, ctx.video_sha(v.video_id), start, end, n, b.frame_style, s.tools.zoom.upscale[ctx.vision],
                s.tools.zoom.interpolation, b.strip_px, s.captioning.clip_crf, b.jpeg_quality,
                None if gemini else s.captioning.qwen.server_video_fps)
    reply, usage, clip = await _ask(ctx, look, a.action)
    if reply is None:
        raise ToolModelError(f"the vision model gave no valid answer twice ({usage.pop('error')}). No frames or calls were "
                             "taken from the look budget; retry once with a simpler action, or move on", usage=usage)
    ctx.frames_used += n
    ctx.zoom_calls += 1
    seen = reply.visible == "yes"
    t0, t1 = frames_to_times(start, end, n, reply.first_frame, reply.last_frame) if seen else (None, None)
    return BoundariesResult(
        handle=ctx.look_handle("B", v.video_id, start, end), video_id=v.video_id, start_s=start, end_s=end, n_frames=n,
        action=a.action, visible=reply.visible, first_frame=reply.first_frame, last_frame=reply.last_frame, seen_from_s=t0,
        seen_to_s=t1, starts_before=seen and reply.first_frame == 1 and start > EPS,
        ends_after=seen and reply.last_frame == n and end < v.duration_s - EPS, evidence=reply.evidence, notes=notes,
        budget=budget_line(ctx.frames_left, ctx.calls_left, b.max_frames, b.max_fps, b.min_span_s, ctx.budget_spent_hint),
        clip_path=clip, usage=usage)


async def _ask(ctx: ToolContext, look: Look, action: str) -> tuple[BoundaryReply | None, dict, str | None]:
    """One look through the reply cache: (reply or None, usage, clip path)."""
    s, b, client, root = ctx.s, ctx.s.tools.boundaries, ctx.client(), ctx.s.paths.zoom_cache
    prompt = load_system_user("boundaries", b.prompt_version)
    media = s.tools.zoom.gemini_media_resolution if ctx.vision == "gemini" else None
    max_tokens = b.max_tokens[ctx.vision]
    inputs = {"frames": look.inputs(), "action": action, "model_id": client.model_id, "schema_version": SCHEMA_VERSION,
              "prompt_sha256": prompt.sha256, "request": dict(client.request_settings(), max_tokens=max_tokens,
                                                              media_resolution=media, video_fps=None, response_format="boundaries")}
    path = root / "boundaries" / client.tag / look.video_id / f"{_sha(inputs)}.json"
    if path.exists():
        rec = json.loads(path.read_text())
        return BoundaryReply(**rec["reply"]), {"tokens_in": rec["tokens_in"], "tokens_out": rec["tokens_out"],
                                               "cost_usd": 0.0, "cached": True, "latency_s": 0.0}, rec["clip_path"]
    user = prompt.user.format(duration=t(look.end - look.start), n_frames=look.n, numbering=NUMBERING[look.style],
                              action=action)
    video = ctx.video_path(look.video_id)
    clip = None
    if look.style == "strip":
        clip = await asyncio.to_thread(strip_clip, look, video, root)
        data = clip.read_bytes()

        async def ask():
            return await client.ask_video(data, prompt.system, user, REPLY_SCHEMA, look.fps, max_tokens=max_tokens,
                                          name="boundaries", media_resolution=media)
    else:
        images = await asyncio.to_thread(labelled_frames, look, video)

        async def ask():
            return await client.ask_images(images, prompt.system, user, REPLY_SCHEMA, max_tokens=max_tokens,
                                           media_resolution=media)

    r = await ask_checked(ask, lambda text: parse_reply(text, look.n))
    cost = gemini_cost(s, r.tokens_in, r.tokens_out) if ctx.vision == "gemini" else 0.0
    usage = {"tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "cost_usd": cost, "cached": False, "latency_s": r.latency_s}
    if r.value is None:
        return None, usage | {"error": r.error}, None
    path.parent.mkdir(parents=True, exist_ok=True)
    clip = str(clip) if clip else None
    write_json_atomic({"inputs": inputs, "reply": r.value.model_dump(), "attempts": r.attempts, "tokens_in": r.tokens_in,
                       "tokens_out": r.tokens_out, "cost_usd": cost, "clip_path": clip,
                       "created": datetime.datetime.now().isoformat(timespec="seconds")}, path)
    return r.value, usage, clip


def frame_of(x: float, start: float, end: float, n: int) -> int:
    """The frame (1 to n) whose slice holds the time x; for showing frames next to a time."""
    return min(n, max(1, math.floor((x - start) / (end - start) * n) + 1))
