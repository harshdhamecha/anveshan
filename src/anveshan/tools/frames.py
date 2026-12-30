"""The frame budget shared by zoom_in and find_boundaries (Stage 5a): one function decides how many frames a zoom samples, what it is charged
and what the "frames left" line says, so the three can never disagree.

    frames(span) = min(max_frames, round(span * max_fps))      e.g. 2 s -> 10, 4 s -> 20, 8 s -> 32, 16 s -> 32

Short spans are sampled densely (up to max_fps), long ones at max_frames / span. The budget is in frames, not
tokens: the same 32 frames cost ~2k tokens on Gemini LOW and ~6k on Qwen at 2x, so a token budget would give
one vision model three times the zooms of the other.
"""

from __future__ import annotations

import math

FITS_SPANS = (16.0, 8.0, 4.0)  # spans named in the "fits" line


def frames_for(span_s: float, max_frames: int, max_fps: float) -> int:
    return max(1, min(max_frames, math.floor(span_s * max_fps + 0.5)))


def sample_fps(span_s: float, n_frames: int) -> float:
    return n_frames / span_s


def fits(frames_left: int, calls_left: int, max_frames: int, max_fps: float,
         spans=FITS_SPANS) -> list[tuple[float, int]]:
    """How many zooms of each span still fit, given the frames and the calls left."""
    return [(s, max(0, min(calls_left, frames_left // frames_for(s, max_frames, max_fps)))) for s in spans]


def budget_line(frames_left: int, calls_left: int, max_frames: int, max_fps: float, min_span_s: float,
                spent_hint: str = "answer from what you have") -> str:
    """e.g. `frames left: 64 → fits 2 looks of 16 s, 2 of 8 s, or 3 of 4 s; look calls left: 3`."""
    if calls_left <= 0 or frames_left < frames_for(min_span_s, max_frames, max_fps):
        return (f"frames left: {frames_left}, look calls left: {max(calls_left, 0)} → the look budget is used up; "
                f"{spent_hint}")
    f = fits(frames_left, calls_left, max_frames, max_fps)
    parts = [f"{n} {'look' if n == 1 else 'looks'} of {s:g} s" if i == 0 else f"{n} of {s:g} s"
             for i, (s, n) in enumerate(f)]
    return f"frames left: {frames_left} → fits {', '.join(parts[:-1])}, or {parts[-1]}; look calls left: {calls_left}"
