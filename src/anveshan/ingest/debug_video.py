"""Render a debug MP4 of the stored perception outputs, for judging tracking and motion by eye.

    uv run python -m anveshan.ingest.debug_video --split dev --videos ID [ID ...]

Re-decodes the sampled frames (same sampler, so frame_idx and t match frames.parquet) and draws
boxes, class names, track ids, the overlay mask outline and the motion scores. Writes
data/perception/<model>/<video_id>/debug.mp4 at the sample rate, upscaled 2x.
"""

import argparse
import colorsys
import json
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import polars as pl

from anveshan.config import load_settings
from anveshan.ingest.decode import DecodeStats, sample_frames
from anveshan.ingest.runlog import perception_root
from anveshan.ingest.videos import load_videos

SCALE = 2


def track_color(tid: int | None) -> tuple[int, int, int]:
    if tid is None:
        return (160, 160, 160)  # untracked: grey
    r, g, b = colorsys.hsv_to_rgb((tid * 0.61803) % 1.0, 0.85, 1.0)  # golden-ratio hues
    return int(b * 255), int(g * 255), int(r * 255)


def render(video_path: Path, out_dir: Path, sample_fps: float, store_conf: float) -> Path:
    meta = json.loads((out_dir / "meta.json").read_text())
    frames = pl.read_parquet(out_dir / "frames.parquet")
    dets = pl.read_parquet(out_dir / "detections.parquet")
    by_frame = {k[0]: g for k, g in dets.group_by("frame_idx")}
    rows = {r["frame_idx"]: r for r in frames.iter_rows(named=True)}
    rects = meta["overlay"]["auto_boxes"] + meta["overlay"]["manual_rects"]

    out = out_dir / "debug.mp4"
    tmp = out_dir / ".debug.tmp.mp4"
    w, h = meta["width"] * SCALE, meta["height"] * SCALE
    with av.open(str(tmp), "w") as container:
        stream = container.add_stream("libx264", rate=round(sample_fps))
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"crf": "23", "preset": "veryfast"}
        stats = DecodeStats(duration=meta["duration"])
        for f in sample_frames(video_path, sample_fps, stats=stats, fmt="bgr24"):
            img = cv2.resize(f.image, (w, h), interpolation=cv2.INTER_LINEAR)
            for x1, y1, x2, y2 in rects:
                cv2.rectangle(img, (x1 * SCALE, y1 * SCALE), (x2 * SCALE, y2 * SCALE), (0, 0, 255), 1)
            g = by_frame.get(f.idx)
            if g is not None:
                for d in g.iter_rows(named=True):
                    c = track_color(d["track_id"])
                    p1 = (int(d["x1"] * SCALE), int(d["y1"] * SCALE))
                    p2 = (int(d["x2"] * SCALE), int(d["y2"] * SCALE))
                    cv2.rectangle(img, p1, p2, c, 2 if d["track_id"] is not None else 1)
                    tid = f"#{d['track_id']}" if d["track_id"] is not None else "-"
                    label = f"{tid} {d['class_name']} {d['conf']:.2f}"
                    cv2.putText(img, label, (p1[0], max(12, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.4, c, 1, cv2.LINE_AA)
            r = rows.get(f.idx, {})

            def fmt(v, spec):
                return "n/a" if v is None else format(v, spec)

            hud = [
                f"t={f.t:6.2f}s  frame={f.idx}",
                f"diff_frac={fmt(r.get('diff_frac'), '.4f')}  diff_mean={fmt(r.get('diff_mean'), '.2f')}",
                f"mog2_frac={fmt(r.get('mog2_frac'), '.4f')}{' (warm-up)' if r.get('mog2_warmup') else ''}",
                f"dets>={store_conf:g}: {r.get('n_detections', 0)}",
            ]
            cv2.rectangle(img, (0, 0), (300, 16 * len(hud) + 6), (0, 0, 0), -1)
            for i, line in enumerate(hud):
                cv2.putText(img, line, (5, 16 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    tmp.replace(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render debug videos from perception outputs.")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--model", help="detector whose outputs to use (default: perception.detector.model)")
    args = ap.parse_args(argv)
    s = load_settings()
    for e in load_videos(s, args.split, args.videos):
        out = render(e.path, perception_root(s, args.model) / e.video_id, s.perception.sample_fps,
                     s.perception.detector.store_conf)
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
