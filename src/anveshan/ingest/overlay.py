"""Find burned-in on-screen clocks so their ticking digits are not counted as motion.

Heuristic, in plain words (one streaming grayscale pass at sample_fps, no blur because clock
digits are only ~6 px tall and a blur washes their changes out):
  1. Compare each frame with the frame 1 second earlier. change_rate_1s[pixel] = share of
     those 1-second comparisons in which the pixel changed (by more than diff_threshold).
     A seconds digit changes on most of them.
  2. Candidates: change_rate_1s >= min_change_rate, only inside the top/bottom edge bands.
  3. Join candidates horizontally into text-line blobs. Reject a blob if
     a) it reaches the inner edge of its band (scene motion clipped by the band), or
     b) the ring of pixels around it is not mostly static, or
     c) it does not "tick". A clock digit jumps once per second and is still in between, so
        its change rate between consecutive sampled frames (0.2 s at 5 fps) is about 1/5 of its
        change rate over 1 s. Real motion changes on every step (ratio ~1). We normalise the
        ratio so that "once per second" = 1.0 and continuous motion ~= sample_fps, and keep
        blobs with tick_score inside [min_tick_score, max_tick_score].
  4. Mask = accepted boxes (padded) + manual rectangles from config. Empty is a valid answer.
Boxes rather than exact pixels: neighbouring digits that change rarely (minutes, hours) are
covered by the padding, and rectangles match the manual-override format.

Tuned by eye on the 32 dev videos (see the stage-1 report): most clocks are found; a few busy or
slowly drifting scene regions near the frame edge still pass, and some clocks are missed.
Use perception.overlay.manual to fix individual videos.
"""

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from anveshan.config import OverlaySettings
from anveshan.ingest.decode import DecodeStats, sample_frames

MIN_STEPS = 3  # need at least this many 1 s comparisons to say anything about a clock
RING_PX = 6  # width of the "is the neighbourhood static?" ring


@dataclass
class OverlayResult:
    mask: np.ndarray  # HxW bool, True = excluded from motion
    auto_boxes: list = field(default_factory=list)
    manual: list = field(default_factory=list)
    preview: np.ndarray | None = None  # grayscale frame from mid-video for the PNG
    box_scores: list = field(default_factory=list)  # diagnostics for meta.json


def change_rates(
    path: Path, sample_fps: float, diff_threshold: int, duration: float
) -> tuple[np.ndarray | None, np.ndarray | None, int, np.ndarray | None]:
    """Stream the video; return (rate_1s, rate_step, n_1s_comparisons, preview_frame)."""
    lag = max(1, round(sample_fps))  # sampled frames per second
    buf: list[np.ndarray] = []
    c1 = cs = None
    n1 = ns = 0
    preview = None
    for f in sample_frames(path, sample_fps, stats=DecodeStats(duration=duration), fmt="gray"):
        g = f.image
        if preview is None and f.t >= duration / 2:
            preview = g
        if buf:
            ch = cv2.absdiff(g, buf[-1]) > diff_threshold
            cs = ch.astype(np.uint32) if cs is None else cs + ch
            ns += 1
        if len(buf) == lag:
            ch = cv2.absdiff(g, buf[0]) > diff_threshold
            c1 = ch.astype(np.uint32) if c1 is None else c1 + ch
            n1 += 1
            buf.pop(0)
        buf.append(g)
    if preview is None and buf:
        preview = buf[-1]
    if n1 == 0:
        return None, None, 0, preview
    return (c1 / n1).astype(np.float32), (cs / ns).astype(np.float32), n1, preview


def find_boxes(
    rate_1s: np.ndarray, rate_step: np.ndarray, lag: int, cfg: OverlaySettings
) -> tuple[list[tuple[int, int, int, int]], list[dict]]:
    """Clock-like boxes [x1, y1, x2, y2) and per-box diagnostics (steps 2-3 of the heuristic)."""
    h, w = rate_1s.shape
    band = max(1, round(h * cfg.edge_band_frac))
    in_band = np.zeros_like(rate_1s, dtype=bool)
    in_band[:band] = True
    in_band[h - band :] = True
    cand = (rate_1s >= cfg.min_change_rate) & in_band
    if not cand.any():
        return [], []
    # Wide, short kernel: joins the digits of one text line without merging lines above/below.
    joined = cv2.dilate(cand.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes, scores = [], []
    for i in range(1, n):
        x, y, bw, bh = (int(v) for v in stats[i, :4])
        # (a) a clock sits wholly inside its band
        if (y < band <= y + bh) or (y + bh > h - band >= y):
            continue
        x1, y1 = max(0, x - cfg.pad_px), max(0, y - cfg.pad_px)
        x2, y2 = min(w, x + bw + cfg.pad_px), min(h, y + bh + cfg.pad_px)
        # (b) static neighbourhood
        rx1, ry1 = max(0, x1 - RING_PX), max(0, y1 - RING_PX)
        rx2, ry2 = min(w, x2 + RING_PX), min(h, y2 + RING_PX)
        ring = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
        ring[y1 - ry1 : y2 - ry1, x1 - rx1 : x2 - rx1] = False
        ring_vals = rate_1s[ry1:ry2, rx1:rx2][ring]
        ring_med = float(np.median(ring_vals)) if ring_vals.size else 1.0
        # (c) ticks once per second: step-rate * lag / 1s-rate ~= 1 for a clock, ~lag for motion
        px = (labels == i) & cand
        tick = float(rate_step[px].mean() * lag / rate_1s[px].mean())
        ok = ring_med < cfg.max_ring_change_rate and cfg.min_tick_score <= tick <= cfg.max_tick_score
        scores.append({"box": [x1, y1, x2, y2], "ring_median": round(ring_med, 3),
                       "tick_score": round(tick, 3), "accepted": ok})
        if ok:
            boxes.append((x1, y1, x2, y2))
    return boxes, scores


def rects_to_mask(rects, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    for x1, y1, x2, y2 in rects:
        mask[max(0, y1) : y2, max(0, x1) : x2] = True
    return mask


def build_overlay_mask(
    path: Path, video_id: str, cfg: OverlaySettings, sample_fps: float,
    shape: tuple[int, int], duration: float,
) -> OverlayResult:
    manual = [tuple(r) for r in cfg.manual.global_] + [
        tuple(r) for r in cfg.manual.per_video.get(video_id, [])
    ]
    auto_boxes: list = []
    scores: list = []
    rate_1s, rate_step, n1, preview = change_rates(path, sample_fps, cfg.diff_threshold, duration)
    if cfg.auto and rate_1s is not None and n1 >= MIN_STEPS:
        auto_boxes, scores = find_boxes(rate_1s, rate_step, max(1, round(sample_fps)), cfg)
    return OverlayResult(rects_to_mask(auto_boxes + manual, shape), auto_boxes, manual, preview, scores)


def save_mask_png(out: Path, ov: OverlayResult) -> None:
    """Mask in translucent red over a mid-video frame, boxes outlined, upscaled 2x for viewing."""
    if ov.preview is None:
        return
    img = cv2.cvtColor(ov.preview, cv2.COLOR_GRAY2BGR)
    red = img.copy()
    red[ov.mask] = (0, 0, 255)
    img = cv2.addWeighted(red, 0.5, img, 0.5, 0)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    for color, rects in (((0, 0, 255), ov.auto_boxes), ((255, 128, 0), ov.manual)):
        for x1, y1, x2, y2 in rects:
            cv2.rectangle(img, (2 * x1, 2 * y1), (2 * x2 - 1, 2 * y2 - 1), color, 1)
    label = f"auto={len(ov.auto_boxes)} manual={len(ov.manual)} masked={ov.mask.mean():.1%}"
    cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.png")
    cv2.imwrite(str(tmp), img)
    tmp.replace(out)
