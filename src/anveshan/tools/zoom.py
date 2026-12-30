"""zoom_in (Stage 5a, Part D): ask the vision model one question about the real footage of a span.

Frames. `frames(span) = min(max_frames, round(span * max_fps))` (anveshan.tools.frames), sampled at the
middle of n equal slices of the span (closest decoded frame, the same closest-PTS rule as Stage 1). Spans
shorter than min_span_s are widened evenly around their centre (inside the video); longer than max_span_s
are refused.

Sending frames.
- Gemini: the clip plays at the sampling rate and is sent with VideoMetadata(fps = that rate), so Gemini
  keeps every frame.
- Qwen: vLLM resamples every video to captioning.qwen.server_video_fps (2 fps) and refuses per-request
  overrides. The sampled frames are therefore encoded at *that* playback rate (Stage 2's approach), so every
  frame is used; the model sees time stretched by sample_fps / 2. The prompt never asks for timestamps.

Region (spatial zoom): a third of the frame (left/centre/right/top/bottom) or a track handle (the union of
that track's boxes over the span), padded by crop_pad_frac of the frame's longer side, cropped and resized
so its longer side is crop_long_side px. Without a region the whole frame is resized by the vision model's
upscale (Qwen 2x, decision 0009). Source CCTV is 320x240, so the crop is where small things become visible.

What a look didn't show: a crop can cut the answer out of the picture, and a long span is looked at thinly. So
unless the answer is yes, the result says how much of the picture was seen and that `unclear` isn't a no, and
which closer or wider look would help, as long as the budget still pays for it (tools.zoom.look_again, off by default).

Answer: {evidence, answer: yes|no|unclear, phase: early|middle|late|throughout}. Evidence comes first in the
schema so the model describes before it concludes; `unclear` lowers the pressure to say yes to a leading
question.

Cache: clips under paths.zoom_cache/clips/<video>/<key>.mp4, answers under
paths.zoom_cache/answers/<model tag>/<video>/<key>.json, keyed by everything that changes them. A cache hit
is charged to the frame budget like a fresh call (the agent's behaviour mustn't depend on the cache) but
costs $0 and is marked cached.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import math
import threading
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import av
import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, ValidationError

from anveshan.caption.clips import encode_frames, resize_frames
from anveshan.ingest.runlog import write_json_atomic
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import ToolModelError, ToolUsageError
from anveshan.tools.frames import budget_line, frames_for
from anveshan.tools.prompts import SystemUserPrompt, load_system_user
from anveshan.tools.render import span as fmt_span
from anveshan.tools.render import t, video_name
from anveshan.tools.schemas import REGION_THIRDS, ZoomArgs, inline_schema

ZOOM_SCHEMA_VERSION = 1
CLIP_VERSION = 1  # bump if sampling, cropping or encoding changes
MAX_ATTEMPTS = 2  # first try + one retry on invalid output (as the caption runner)
EPS = 1e-6


class ZoomAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence: str
    answer: Literal["yes", "no", "unclear"]
    phase: Literal["early", "middle", "late", "throughout"]


ZOOM_JSON_SCHEMA = inline_schema(ZoomAnswer)


# ---------------------------------------------------------------- parameters and spans


@dataclass(frozen=True)
class ZoomParams:
    """Everything about how a zoom looks at the footage; tools.zoom plus per-model values. The G3 evaluation
    builds variants of this, so the tool and the evaluation run the same code."""

    vision: str
    max_frames: int
    max_fps: float
    min_span_s: float
    max_span_s: float
    upscale: float
    media_resolution: str | None  # Gemini only
    crop_pad_frac: float
    crop_long_side: int
    interpolation: str
    max_tokens: int
    crf: int
    playback_fps: float | None  # None: the sampling rate (Gemini); else fixed (Qwen: server_video_fps)

    @classmethod
    def from_settings(cls, s, vision: str, **overrides) -> ZoomParams:
        z = s.tools.zoom
        p = cls(vision=vision, max_frames=z.max_frames, max_fps=z.max_fps, min_span_s=z.min_span_s,
                max_span_s=z.max_span_s, upscale=z.upscale.get(vision, 1.0),
                media_resolution=z.gemini_media_resolution if vision == "gemini" else None,
                crop_pad_frac=z.crop_pad_frac, crop_long_side=z.crop_long_side, interpolation=z.interpolation,
                max_tokens=z.max_tokens[vision], crf=s.captioning.clip_crf,
                playback_fps=s.captioning.qwen.server_video_fps if vision == "qwen" else None)
        return cls(**{**asdict(p), **overrides})


def plan_span(from_s: float, to_s: float, duration: float, p, tool: str = "zoom_in",
              too_long: str = "Split it, or use get_timeline / search_events to find the part to look at",
              ) -> tuple[float, float, list[str]]:
    """The span actually looked at: checked, clamped to the video and widened to min_span_s. p: this tool's settings."""
    notes = []
    if to_s <= from_s:
        raise ToolUsageError(f"to_s ({t(to_s)}) must be later than from_s ({t(from_s)})")
    if from_s >= duration:
        raise ToolUsageError(f"from_s={t(from_s)} is past the end; the video is {t(duration)} s long")
    if to_s - from_s > p.max_span_s + EPS:
        raise ToolUsageError(f"the span {fmt_span(from_s, to_s)} is {t(to_s - from_s)} s long; {tool} looks at "
                             f"{p.max_span_s:g} s at most. {too_long}")
    a, b = max(0.0, from_s), min(duration, to_s)
    if (a, b) != (from_s, to_s):
        notes.append(f"note: clamped to the video (0.0–{t(duration)} s)")
    if b - a < p.min_span_s - EPS:
        need = min(p.min_span_s, duration)
        c = (a + b) / 2
        a = min(max(0.0, c - need / 2), duration - need)
        a, b = max(0.0, a), max(0.0, a) + need
        notes.append(f"note: widened to {fmt_span(a, b)} (a look covers at least {p.min_span_s:g} s)")
    return a, b, notes


def region_box(name: str, w: int, h: int) -> tuple[int, int, int, int]:
    third_w, third_h = w / 3, h / 3
    boxes = {"left": (0, 0, third_w, h), "centre": (third_w, 0, 2 * third_w, h), "right": (2 * third_w, 0, w, h),
             "top": (0, 0, w, third_h), "bottom": (0, 2 * third_h, w, h)}
    x1, y1, x2, y2 = boxes[name]
    return round(x1), round(y1), round(x2), round(y2)


def pad_box(box, w: int, h: int, pad_frac: float) -> tuple[int, int, int, int]:
    pad = pad_frac * max(w, h)
    x1, y1, x2, y2 = box
    return (max(0, math.floor(x1 - pad)), max(0, math.floor(y1 - pad)),
            min(w, math.ceil(x2 + pad)), min(h, math.ceil(y2 + pad)))


def boxes_union(dets: pl.DataFrame) -> tuple[float, float, float, float] | None:
    if dets.height == 0:
        return None
    return (float(dets["x1"].min()), float(dets["y1"].min()), float(dets["x2"].max()), float(dets["y2"].max()))


@lru_cache(maxsize=8)
def load_detections(path: str) -> pl.DataFrame:
    return pl.read_parquet(path, columns=["t", "track_id", "class_name", "conf", "x1", "y1", "x2", "y2"])


PEOPLE_LABEL = "the area where people are"


def people_box(ctx: ToolContext, video_id: str, start: float, end: float) -> tuple[int, int, int, int] | None:
    """Padded union of every person box in [start, end] (tools.tracks.person_classes); None if no one is seen."""
    s = ctx.s
    d = load_detections(str(ctx.perception_dir(video_id) / "detections.parquet")).filter(
        pl.col("class_name").is_in(s.tools.tracks.person_classes) & (pl.col("t") >= start) & (pl.col("t") <= end))
    box = boxes_union(d)
    w, h = ctx.frame_size(video_id)
    return None if box is None else pad_box(box, w, h, s.tools.zoom.crop_pad_frac)


def parse_region(region: str | None) -> tuple[str, str | None]:
    """('default', None) | ('whole', None) | ('third', name) | ('track', handle)."""
    if region is None or not region.strip():
        return "default", None
    if region.strip().lower() in ("whole", "whole frame", "none", "all"):
        return "whole", None
    r = region.strip().lower()
    if r == "center":
        r = "centre"
    if r in REGION_THIRDS:
        return "third", r
    if r.startswith("t") and r[1:].isdigit():
        return "track", region.strip().upper()
    raise ToolUsageError(f"region {region!r} is not one of {', '.join(REGION_THIRDS)}, whole, or a track handle like "
                         "T3 from list_tracks")


# ---------------------------------------------------------------- clips


@dataclass(frozen=True)
class ZoomSpec:
    video_id: str
    video_sha256: str
    start: float
    end: float
    n_frames: int
    box: tuple[int, int, int, int] | None  # crop in source pixels, None = whole frame
    region_label: str  # "whole frame", "left third", "a tracked person", ... (for the prompt and the result)
    params: ZoomParams = field(compare=False)

    @property
    def sample_fps(self) -> float:
        return self.n_frames / (self.end - self.start)

    @property
    def playback_fps(self) -> float:
        return self.params.playback_fps or self.sample_fps

    def clip_inputs(self) -> dict:
        p = self.params
        return {"clip_version": CLIP_VERSION, "video_sha256": self.video_sha256, "start": round(self.start, 4),
                "end": round(self.end, 4), "n_frames": self.n_frames, "box": list(self.box) if self.box else None,
                "upscale": p.upscale if self.box is None else None,
                "crop_long_side": p.crop_long_side if self.box else None, "interpolation": p.interpolation,
                "playback_fps": round(self.playback_fps, 6), "crf": p.crf}

    @property
    def clip_key(self) -> str:
        return hashlib.sha256(json.dumps(self.clip_inputs(), sort_keys=True).encode()).hexdigest()


def sample_span(path: Path, start: float, end: float, n: int) -> tuple[list[np.ndarray], list[float]]:
    """n frames at the middles of n equal slices of [start, end]: the decoded frame closest to each target
    (ties: the earlier one), seeking to the keyframe before the span instead of decoding the whole video."""
    targets = [start + (i + 0.5) * (end - start) / n for i in range(n)]
    imgs: list[np.ndarray] = []
    times: list[float] = []
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        t0, tb = st.start_time or 0, st.time_base
        c.seek(int(max(0.0, start - 1.0) / tb) + t0, stream=st, backward=True, any_frame=False)
        prev = None
        k = 0
        for frame in c.decode(st):
            if frame.pts is None:
                continue
            tt = float((frame.pts - t0) * tb)
            while k < n and tt >= targets[k]:
                use = prev if prev is not None and abs(prev[0] - targets[k]) <= abs(tt - targets[k]) else (tt, frame)
                imgs.append(use[1].to_ndarray(format="bgr24"))
                times.append(use[0])
                k += 1
            if k >= n:
                break
            prev = (tt, frame)
        while k < n and prev is not None:  # targets after the last decoded frame
            imgs.append(prev[1].to_ndarray(format="bgr24"))
            times.append(prev[0])
            k += 1
    if not imgs:
        raise ToolUsageError(f"no frames could be decoded in {fmt_span(start, end)}")
    return imgs, times


def prepare_frames(imgs: list[np.ndarray], spec: ZoomSpec) -> list[np.ndarray]:
    p = spec.params
    if spec.box is None:
        return resize_frames(imgs, p.upscale, p.interpolation)
    import cv2

    x1, y1, x2, y2 = spec.box
    crops = [im[y1:y2, x1:x2] for im in imgs]
    h, w = crops[0].shape[:2]
    f = p.crop_long_side / max(h, w)
    flag = {"cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[p.interpolation]
    return [cv2.resize(c, (max(2, round(w * f)), max(2, round(h * f))), interpolation=flag) for c in crops]


_CLIP_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def build_clip(spec: ZoomSpec, video_path: Path, root: Path) -> tuple[Path, dict]:
    """The model-input clip of a spec (cached by its key) and its sidecar. Two questions about the same span
    share one clip; a per-key lock stops two threads writing it at once (their temp names would collide)."""
    with _LOCKS_GUARD:
        lock = _CLIP_LOCKS.setdefault(spec.clip_key, threading.Lock())
    with lock:
        return _build_clip(spec, video_path, root)


def _build_clip(spec: ZoomSpec, video_path: Path, root: Path) -> tuple[Path, dict]:
    d = root / "clips" / spec.video_id
    clip, meta_path = d / f"{spec.clip_key}.mp4", d / f"{spec.clip_key}.json"
    if clip.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("clip_inputs") == spec.clip_inputs():
            return clip, meta
    imgs, times = sample_span(video_path, spec.start, spec.end, spec.n_frames)
    frames = prepare_frames(imgs, spec)
    encode_frames(frames, spec.playback_fps, clip, spec.params.crf)
    h, w = frames[0].shape[:2]
    meta = {"clip_inputs": spec.clip_inputs(), "frame_times": [round(x, 4) for x in times], "width": w - w % 2,
            "height": h - h % 2, "sample_fps": spec.sample_fps, "playback_fps": spec.playback_fps,
            "time_stretch": spec.sample_fps / spec.playback_fps}
    d.mkdir(parents=True, exist_ok=True)
    write_json_atomic(meta, meta_path)
    return clip, meta


# ---------------------------------------------------------------- asking


@dataclass
class ZoomCall:
    answer: ZoomAnswer | None
    error: str | None
    cached: bool
    tokens_in: int | None
    tokens_out: int | None
    cost_usd: float
    latency_s: float
    clip_path: str | None
    answer_key: str


def request_settings(client, p: ZoomParams, spec: ZoomSpec) -> dict:
    """What changes the answer, on top of the client's own settings (which describe a caption call)."""
    rs = dict(client.request_settings(), max_tokens=p.max_tokens, response_format="zoom_answer")
    if p.vision == "gemini":
        rs.update(media_resolution=p.media_resolution, video_fps=round(spec.playback_fps, 6))
    return rs


def user_text(prompt: SystemUserPrompt, spec: ZoomSpec, question: str) -> str:
    note = "" if spec.box is None else f" The view is cropped to {spec.region_label} and enlarged."
    return prompt.user.format(duration=f"{spec.end - spec.start:.1f}", n_frames=spec.n_frames, region_note=note,
                              question=question)


def answer_key_inputs(client, prompt: SystemUserPrompt, spec: ZoomSpec, question: str) -> dict:
    return {"clip_key": spec.clip_key, "question": question, "model_id": client.model_id,
            "prompt": {"name": prompt.name, "version": prompt.version, "sha256": prompt.sha256},
            "schema_version": ZOOM_SCHEMA_VERSION, "region_label": spec.region_label,
            "request_settings": request_settings(client, spec.params, spec)}


def answer_path(root: Path, tag: str, video_id: str, key: str) -> Path:
    return root / "answers" / tag / video_id / f"{key}.json"


def gemini_cost(s, tokens_in: int | None, tokens_out: int | None) -> float:
    g = s.captioning.gemini
    return ((tokens_in or 0) * g.price_input_per_mtok + (tokens_out or 0) * g.price_output_per_mtok) / 1e6


async def ask_zoom(s, client, spec: ZoomSpec, video_path: Path, question: str, prompt: SystemUserPrompt,
                   cache_root: Path, *, read_cache: bool = True) -> ZoomCall:
    """One zoom question, through the answer cache. Invalid output is retried once; a call that still has no
    valid answer is returned with `error` (and not cached, so a later run tries again)."""
    ki = answer_key_inputs(client, prompt, spec, question)
    key = hashlib.sha256(json.dumps(ki, sort_keys=True, default=str).encode()).hexdigest()
    path = answer_path(cache_root, client.tag, spec.video_id, key)
    if read_cache and path.exists():
        rec = json.loads(path.read_text())
        if rec.get("key") == key:
            return ZoomCall(ZoomAnswer(**rec["answer"]), None, True, rec["tokens_in"], rec["tokens_out"], 0.0,
                            0.0, rec.get("clip_path"), key)
    clip_path, _ = await asyncio.to_thread(build_clip, spec, video_path, cache_root)
    clip = clip_path.read_bytes()
    system, user = prompt.system, user_text(prompt, spec, question)
    p = spec.params

    async def ask():
        return await client.ask_video(clip, system, user, ZOOM_JSON_SCHEMA, spec.playback_fps, max_tokens=p.max_tokens,
                                      name="zoom_answer", media_resolution=p.media_resolution)

    r = await ask_checked(ask, ZoomAnswer.model_validate_json)
    cost = gemini_cost(s, r.tokens_in, r.tokens_out) if p.vision == "gemini" else 0.0
    if r.value is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic({"key": key, "key_inputs": ki, "answer": r.value.model_dump(), "attempts": r.attempts,
                           "tokens_in": r.tokens_in, "tokens_out": r.tokens_out, "cost_usd": cost,
                           "clip_path": str(clip_path),
                           "created": datetime.datetime.now().isoformat(timespec="seconds")}, path)
    return ZoomCall(r.value, r.error, False, r.tokens_in, r.tokens_out, cost, r.latency_s, str(clip_path), key)


@dataclass
class Checked:
    value: Any  # None: no valid reply
    error: str | None
    attempts: list[dict]
    tokens_in: int
    tokens_out: int  # thinking included
    latency_s: float


async def ask_checked(ask, parse) -> Checked:
    """Ask a model until `parse` accepts its text, at most MAX_ATTEMPTS times; every attempt is paid for."""
    attempts, value, error = [], None, None
    tin = tout = 0
    latency = 0.0
    for _ in range(MAX_ATTEMPTS):
        raw = await ask()
        tin += raw.prompt_tokens or 0
        tout += (raw.output_tokens or 0) + (raw.thinking_tokens or 0)
        latency += raw.latency_s
        a = {"raw_text": raw.text, "prompt_tokens": raw.prompt_tokens, "output_tokens": raw.output_tokens,
             "thinking_tokens": raw.thinking_tokens, "finish_reason": raw.finish_reason,
             "latency_s": round(raw.latency_s, 3)}
        try:
            if raw.truncated or not raw.text:
                raise ValueError(f"no complete output (finish_reason={raw.finish_reason})")
            value = parse(raw.text)
            attempts.append(a)
            error = None
            break
        except (ValidationError, ValueError) as e:
            error = f"invalid output: {str(e)[:300]}"
            attempts.append({**a, "error": error})
    return Checked(value, error, attempts, tin, tout, latency)


# ---------------------------------------------------------------- the tool


class ZoomResult(BaseModel):
    handle: str
    video_id: str
    from_s: float
    to_s: float
    start_s: float
    end_s: float
    region: str
    n_frames: int
    answer: str
    evidence: str
    phase: str
    notes: list[str]
    budget: str
    clip_path: str | None
    usage: dict
    look_again: list[str] = []

    def render(self, scoped: bool = False) -> str:
        lines = list(self.notes)
        lines.append(f"{self.handle}  zoom {video_name(self.video_id, scoped)} {fmt_span(self.start_s, self.end_s)}, {self.region}, "
                     f"{self.n_frames} frames: {self.answer} ({self.phase})")
        lines.append(f"evidence: {self.evidence}")
        lines += self.look_again
        lines.append(self.budget)
        return "\n".join(lines)


def resolve_region(ctx: ToolContext, video_id: str, region: str | None, start: float, end: float,
                   p: ZoomParams) -> tuple[tuple[int, int, int, int] | None, str]:
    kind, val = parse_region(region)
    if kind == "default" and ctx.s.tools.zoom.default_region == "people":
        box = people_box(ctx, video_id, start, end)
        return (box, PEOPLE_LABEL) if box is not None else (None, "whole frame")
    if kind in ("default", "whole"):
        return None, "whole frame"
    w, h = ctx.frame_size(video_id)
    if kind == "third":
        return region_box(val, w, h), f"the {val} third"
    tv, tid = ctx.resolve_track(val)
    if tv != video_id:
        raise ToolUsageError(f"{val} is a track of {ctx.video_name(tv)}, not of {ctx.video_name(video_id)}")
    dets = load_detections(str(ctx.perception_dir(video_id) / "detections.parquet")).filter(
        pl.col("track_id") == tid)
    inside = dets.filter((pl.col("t") >= start - EPS) & (pl.col("t") <= end + EPS))
    box = boxes_union(inside)
    if box is None:
        seen = f"{t(dets['t'].min())}–{t(dets['t'].max())} s" if dets.height else "never"
        raise ToolUsageError(f"{val} is not visible in {fmt_span(start, end)} (it is seen {seen}); zoom where it is "
                             "visible, or leave region out")
    return pad_box(box, w, h, p.crop_pad_frac), f"the area of {val} ({dets['class_name'][0]})"


def look_again(answer: str, spec: ZoomSpec, frame: tuple[int, int], frames_left: int, calls_left: int) -> list[str]:
    """What a look that didn't say yes may have missed, and the look that would show it if the budget allows one."""
    if answer == "yes":
        return []
    p, out = spec.params, []
    if spec.box is not None:
        x1, y1, x2, y2 = spec.box
        share = (x2 - x1) * (y2 - y1) / (frame[0] * frame[1])
        if share < 1:
            hint = "; region whole shows all of it" if calls_left > 0 and frames_left >= spec.n_frames else ""
            out.append(f"note: this look saw only {max(1, min(99, round(100 * share)))}% of the picture ({spec.region_label}){hint}")
    if answer == "unclear":
        dense = p.max_frames / p.max_fps  # the longest span still looked at at max_fps
        closer = (spec.end - spec.start > dense + EPS and calls_left > 0
                  and frames_left >= frames_for(p.min_span_s, p.max_frames, p.max_fps))
        hint = (f"; this look had {spec.sample_fps:.1f} frames per second, one of {dense:g} s or less has {p.max_fps:g}"
                if closer else "")
        out.append(f"note: unclear is not a no{hint}")
    return out


def call_usage(call: ZoomCall) -> dict:
    return {"tokens_in": call.tokens_in, "tokens_out": call.tokens_out, "cost_usd": call.cost_usd,
            "cached": call.cached, "latency_s": call.latency_s}


def check_budget(ctx: ToolContext, n: int, p) -> None:
    """Refuse a look of n frames that the budget shared by zoom_in and find_boundaries can't pay for."""
    if ctx.calls_left <= 0:
        raise ToolUsageError(f"the look budget is used up ({ctx.zoom_max_calls} of {ctx.zoom_max_calls} calls); "
                             f"{ctx.budget_spent_hint}")
    if n > ctx.frames_left:
        fits = ctx.frames_left >= frames_for(p.min_span_s, p.max_frames, p.max_fps)
        hint = (f"a look of at most {ctx.frames_left / p.max_fps:.1f} s still fits" if fits
                else f"no look fits any more; {ctx.budget_spent_hint}")
        raise ToolUsageError(f"this look needs {n} frames but only {ctx.frames_left} are left; {hint}")


async def zoom_in(ctx: ToolContext, a: ZoomArgs) -> ZoomResult:
    s = ctx.s
    v = ctx.video(a.video)
    p = ZoomParams.from_settings(s, ctx.vision)
    start, end, notes = plan_span(a.from_s, a.to_s, v.duration_s, p)
    n = frames_for(end - start, p.max_frames, p.max_fps)
    check_budget(ctx, n, p)
    box, label = resolve_region(ctx, v.video_id, a.region, start, end, p)
    spec = ZoomSpec(v.video_id, ctx.video_sha(v.video_id), start, end, n, box, label, p)
    prompt = load_system_user("zoom", s.tools.zoom.prompt_version)
    call = await ask_zoom(s, ctx.client(), spec, ctx.video_path(v.video_id), a.question, prompt, s.paths.zoom_cache)
    if call.answer is None:
        raise ToolModelError(f"the vision model gave no valid answer twice ({call.error}). No frames or calls were taken "
                             "from the look budget; retry once with a simpler question, or move on",
                             usage=call_usage(call))
    ctx.frames_used += n
    ctx.zoom_calls += 1
    return ZoomResult(handle=ctx.look_handle("Z", v.video_id, start, end), video_id=v.video_id, from_s=a.from_s, to_s=a.to_s, start_s=start, end_s=end, region=label, n_frames=n,
                      answer=call.answer.answer, evidence=call.answer.evidence, phase=call.answer.phase, notes=notes,
                      budget=budget_line(ctx.frames_left, ctx.calls_left, p.max_frames, p.max_fps, p.min_span_s,
                                         ctx.budget_spent_hint),
                      clip_path=call.clip_path,
                      usage=call_usage(call),
                      look_again=(look_again(call.answer.answer, spec, ctx.frame_size(v.video_id), ctx.frames_left,
                                             ctx.calls_left) if s.tools.zoom.look_again else []))
