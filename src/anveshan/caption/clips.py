"""Window clips: the frames each model sees, extracted once and shared by every model.

Model-input clip: frames sampled at captioning.fps with Stage 1's closest-PTS sampler (real
timestamps), encoded as H.264 whose playback rate equals that fps, so every video frame is exactly
one sampled frame. Both vLLM's Qwen3-VL loader and Gemini sample a video at "fps" frames per
second of playback; with playback rate == requested fps they keep every frame (verified by the
probe command). The clip has no audio stream (it is built from frames), so Gemini bills no audio.

Preview clip (viewer only): the source frames of the window at the source frame rate.
"""

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from anveshan.ingest.decode import sample_frames
from anveshan.ingest.windows import window_frame_mask

log = logging.getLogger(__name__)
CLIP_FORMAT_VERSION = 1  # bump if the encoding changes; part of the caption cache key


@dataclass(frozen=True)
class Window:
    video_id: str
    window_idx: int
    start: float
    end: float
    is_last: bool


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _rate(fps: float) -> Fraction:
    return Fraction(fps).limit_denominator(1000)


def _even(img: np.ndarray) -> np.ndarray:
    # yuv420p needs even width and height; crop one pixel row/column if odd (recorded as sent size)
    h, w = img.shape[:2]
    return img[: h - h % 2, : w - w % 2]


class ClipWriter:
    """Streaming H.264 MP4 writer: playback rate fps, one appended frame per video frame.

    Writes to a temp name and renames on close, so a crash never leaves a truncated clip under
    the real name and two processes writing the same clip can't interleave.
    """

    def __init__(self, path: Path, fps: float, crf: int, preset: str = "veryfast"):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_name(f".{path.stem}.tmp-{os.getpid()}.mp4")
        self.rate = _rate(fps)
        self.crf, self.preset = crf, preset
        self.out = av.open(str(self.tmp), "w")
        self.st = None
        self.n = 0

    def add(self, img: np.ndarray) -> None:
        img = np.ascontiguousarray(_even(img))
        if self.st is None:
            st = self.out.add_stream("libx264", rate=self.rate)
            st.width, st.height = img.shape[1], img.shape[0]
            st.pix_fmt = "yuv420p"
            # bf=0: no B-frames, so decode order == display order
            st.options = {"preset": self.preset, "crf": str(self.crf), "bf": "0"}
            self.st = st
        vf = av.VideoFrame.from_ndarray(img, format="bgr24")
        vf.pts = self.n  # frame n is shown at n / fps (setting the stream time_base breaks muxing)
        vf.time_base = 1 / self.rate
        for pkt in self.st.encode(vf):
            self.out.mux(pkt)
        self.n += 1

    def close(self) -> None:
        if self.st is not None:
            for pkt in self.st.encode():
                self.out.mux(pkt)
        self.out.close()
        if self.n:
            self.tmp.replace(self.path)
        else:
            self.tmp.unlink(missing_ok=True)


def encode_frames(frames: list[np.ndarray], fps: float, path: Path, crf: int) -> None:
    w = ClipWriter(path, fps, crf)
    try:
        for img in frames:
            w.add(img)
    finally:
        w.close()


INTERPOLATIONS = ("cubic", "linear", "nearest")


def resize_frames(imgs: list[np.ndarray], scale: float, interp: str) -> list[np.ndarray]:
    """Upscale every frame by `scale` with cv2 (Stage 3c: Qwen sees 320x240 sources at 2x)."""
    if scale == 1:
        return imgs
    import cv2

    flag = {"cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[interp]
    return [cv2.resize(im, None, fx=scale, fy=scale, interpolation=flag) for im in imgs]


def model_clip_paths(root: Path, grid: str, fps: float, w: Window, scale: float = 1.0) -> tuple[Path, Path]:
    # native-size clips keep their original folder, so Stage 2's clips stay valid
    d = root / "model" / grid / (f"fps{fps:g}" if scale == 1 else f"fps{fps:g}_x{scale:g}") / w.video_id
    return d / f"{w.window_idx:04d}.mp4", d / f"{w.window_idx:04d}.json"


def preview_clip_path(root: Path, grid: str, w: Window) -> Path:
    return root / "preview" / grid / w.video_id / f"{w.window_idx:04d}.mp4"


def load_clip_meta(meta_path: Path) -> dict | None:
    try:
        return json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _clip_ok(meta_path: Path, clip_path: Path, video_sha: str, w: Window, fps: float, crf: int,
             scale: float = 1.0, interp: str = "cubic") -> bool:
    m = load_clip_meta(meta_path)
    return bool(m and clip_path.exists() and m["video_sha256"] == video_sha
                and m["start"] == w.start and m["end"] == w.end and m["fps"] == fps
                and m["crf"] == crf and m["clip_format_version"] == CLIP_FORMAT_VERSION
                and m.get("scale", 1.0) == scale and (scale == 1 or m.get("interp") == interp))


def build_model_clips(video_path: Path, windows: list[Window], fps: float, crf: int,
                      root: Path, grid: str, force: bool = False, scale: float = 1.0,
                      interp: str = "cubic") -> dict[int, dict]:
    """Write the model-input clip (+ JSON sidecar) for each window; return sidecars by window_idx.

    The video is decoded once at `fps` for all windows; frames are assigned to windows with the
    same half-open rule Stage 1 uses for window statistics. With scale != 1 the frames are resized
    before encoding and the clips go to their own folder (model_clip_paths).
    """
    if interp not in INTERPOLATIONS:
        raise ValueError(f"unknown interpolation {interp!r}")
    video_sha = file_sha256(video_path)
    todo = [w for w in windows
            if force or not _clip_ok(*reversed(model_clip_paths(root, grid, fps, w, scale)), video_sha, w, fps,
                                     crf, scale, interp)]
    if todo:
        frames = list(sample_frames(video_path, fps))
        t = np.array([f.t for f in frames])
        for w in todo:
            sel = np.flatnonzero(window_frame_mask(t, w.start, w.end, w.is_last))
            clip_path, meta_path = model_clip_paths(root, grid, fps, w, scale)
            if sel.size == 0:
                log.warning("%s window %d: no frames in [%.2f, %.2f)", w.video_id, w.window_idx, w.start, w.end)
                continue
            imgs = resize_frames([frames[i].image for i in sel], scale, interp)
            encode_frames(imgs, fps, clip_path, crf)
            h, wd = _even(imgs[0]).shape[:2]
            meta = {"video_id": w.video_id, "window_idx": w.window_idx, "start": w.start, "end": w.end,
                    "video_sha256": video_sha, "fps": fps, "crf": crf,
                    "clip_format_version": CLIP_FORMAT_VERSION, "n_frames": int(sel.size),
                    "frame_times": [round(float(t[i]), 4) for i in sel], "width": wd, "height": h,
                    "audio": False, "clip_sha256": file_sha256(clip_path)}
            if scale != 1:  # native clips keep Stage 2's sidecar fields exactly
                meta |= {"scale": scale, "interp": interp}
            tmp = meta_path.with_name(f".{meta_path.name}.tmp-{os.getpid()}")
            tmp.write_text(json.dumps(meta, indent=1))
            tmp.replace(meta_path)
    out = {}
    for w in windows:
        m = load_clip_meta(model_clip_paths(root, grid, fps, w, scale)[1])
        if m:
            out[w.window_idx] = m
    return out


def build_preview_clips(video_path: Path, windows: list[Window], root: Path, grid: str,
                        crf: int = 23, force: bool = False) -> None:
    """Source-fps clips of each window for the HTML viewer, in one streaming decoding pass.

    Windows overlap, so a frame may go to several open writers; a writer is closed as soon as the
    stream passes its window end, so only ~W/S writers are open at once.
    """
    todo = sorted((w for w in windows if force or not preview_clip_path(root, grid, w).exists()),
                  key=lambda w: w.start)
    if not todo:
        return
    with av.open(str(video_path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        fps = float(st.average_rate or 25)
        start0 = st.start_time or 0
        open_w: dict[int, ClipWriter] = {}
        nxt = 0
        try:
            for frame in c.decode(st):
                if frame.pts is None:
                    continue
                t = float((frame.pts - start0) * st.time_base)
                while nxt < len(todo) and todo[nxt].start <= t:
                    open_w[nxt] = ClipWriter(preview_clip_path(root, grid, todo[nxt]), fps, crf)
                    nxt += 1
                img = None
                for k in list(open_w):
                    w = todo[k]
                    if t < w.end or (w.is_last and t <= w.end):
                        img = img if img is not None else frame.to_ndarray(format="bgr24")
                        open_w[k].add(img)
                    else:
                        open_w.pop(k).close()
                if nxt >= len(todo) and not open_w:
                    break
        finally:
            for wr in open_w.values():
                wr.close()
