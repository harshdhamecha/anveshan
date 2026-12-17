"""Stage 1, derived step: time windows built from the stored per-frame tables.

    uv run python -m anveshan.ingest.windows --split dev [--window 8 --stride 6] [--videos ID ...]

Fast (milliseconds per video): reads frames/detections/tracks.parquet + meta.json, never decodes
video or runs a model. Writes data/perception/<model>/<split>/<video_id>/windows_W{W}_S{S}.parquet.

Why overlapping windows: with length W and stride S, any event lasting at most W - S seconds
lies entirely inside at least one window. (Its start falls in some [i*S, (i+1)*S) and it ends
at most W - S later, i.e. before i*S + W.) With 8/6 that is any event of up to 2 s; longer
events are split across windows but still seen.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.config import MOTION_SIGNALS, load_settings
from anveshan.ingest.runlog import (
    grid_tag,
    perception_root,
    run_folder,
    start_run,
    video_dir,
    write_parquet_atomic,
)
from anveshan.ingest.schemas import CLASS_STAT
from anveshan.ingest.videos import load_videos

log = logging.getLogger("anveshan.windows")

EPS = 1e-9  # float tolerance for grid comparisons (i * S accumulates rounding error)


def make_grid(duration: float, length: float, stride: float, min_window: float) -> list[tuple[float, float]]:
    """Window i spans [i*S, min(i*S + W, duration)], for every start earlier than duration.

    A final window shorter than min_window is dropped, unless it is the only window.
    """
    if duration <= 0:
        return []
    grid = []
    i = 0
    while (start := i * stride) < duration - EPS:
        grid.append((start, min(start + length, duration)))
        i += 1
    if len(grid) > 1 and grid[-1][1] - grid[-1][0] < min_window - EPS:
        grid.pop()
    return grid


def heartbeat_flags(starts: list[float], duration: float, every: float) -> list[bool]:
    """For each k with k*H < duration, flag the window whose start is closest to k*H.

    Ties go to the earlier window (argmin returns the first of equal values, starts are sorted).
    """
    flags = [False] * len(starts)
    if not starts:
        return flags
    s = np.asarray(starts)
    k = 0
    while (target := k * every) < duration - EPS:
        flags[int(np.argmin(np.abs(s - target)))] = True
        k += 1
    return flags


def window_frame_mask(t: np.ndarray, start: float, end: float, is_last: bool) -> np.ndarray:
    # Half-open [start, end), except the last window, which also owns a frame exactly at the end.
    return (t >= start - EPS) & ((t <= end + EPS) if is_last else (t < end - EPS))


def _stats(values: np.ndarray) -> tuple[float | None, float | None, float | None]:
    v = values[~np.isnan(values)]
    if v.size == 0:
        return None, None, None
    # p90 uses numpy's default linear interpolation between order statistics.
    return float(v.max()), float(v.mean()), float(np.percentile(v, 90))


def build_windows(
    video_id: str, duration: float, frames: pl.DataFrame, detections: pl.DataFrame,
    length: float, stride: float, min_window: float, heartbeat_s: float, min_conf: float,
) -> pl.DataFrame:
    """One row per window: motion stats, per-class object stats, tracks, heartbeat flag.

    Object counts use detections with conf >= min_conf (the gate's threshold, not the storage
    threshold). Tracks are any track with a stored detection in the window.
    """
    grid = make_grid(duration, length, stride, min_window)
    t = frames["t"].to_numpy()
    fidx = frames["frame_idx"].to_numpy()
    motion = {c: frames[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in MOTION_SIGNALS}
    # MOG2 statistics skip warm-up frames (the background model is still learning).
    motion["mog2_frac"] = np.where(frames["mog2_warmup"].to_numpy(), np.nan, motion["mog2_frac"])

    strong = detections.filter(pl.col("conf") >= min_conf)
    classes = sorted(strong["class_name"].unique().to_list())
    # per (frame, class) counts -> dense matrix [frame_idx, class]
    counts = np.zeros((len(fidx), len(classes)), dtype=np.int32)
    if classes:
        row_of = {int(f): i for i, f in enumerate(fidx)}
        col_of = {c: j for j, c in enumerate(classes)}
        per = strong.group_by("frame_idx", "class_name").len()
        for f, c, n in per.iter_rows():
            if int(f) in row_of:
                counts[row_of[int(f)], col_of[c]] = n
    det_frame = detections["frame_idx"].to_numpy()
    det_track = detections["track_id"].to_numpy()

    rows = []
    hb = heartbeat_flags([s for s, _ in grid], duration, heartbeat_s)
    for i, (start, end) in enumerate(grid):
        in_win = window_frame_mask(t, start, end, i == len(grid) - 1)
        row = {"video_id": video_id, "window_idx": i, "start": start, "end": end,
               "n_frames": int(in_win.sum())}
        for c in MOTION_SIGNALS:
            row[f"{c}_max"], row[f"{c}_mean"], row[f"{c}_p90"] = _stats(motion[c][in_win])
        sub = counts[in_win]
        row["class_stats"] = [
            {"class_name": c, "max_count": int(sub[:, j].max()) if len(sub) else 0,
             "n_frames": int((sub[:, j] > 0).sum())}
            for j, c in enumerate(classes)
        ]
        frames_in = set(fidx[in_win].tolist())
        sel = np.isin(det_frame, list(frames_in)) & ~np.isnan(det_track.astype(float))
        tids = sorted({int(x) for x in det_track[sel]})
        row["track_ids"] = tids
        row["n_tracks"] = len(tids)
        row["is_heartbeat"] = hb[i]
        row["obj_min_conf"] = min_conf
        rows.append(row)

    schema = {
        "video_id": pl.String, "window_idx": pl.Int32, "start": pl.Float64, "end": pl.Float64,
        "n_frames": pl.Int32,
        **{f"{c}_{a}": pl.Float64 for c in MOTION_SIGNALS for a in ("max", "mean", "p90")},
        "class_stats": pl.List(CLASS_STAT), "track_ids": pl.List(pl.Int32), "n_tracks": pl.Int32,
        "is_heartbeat": pl.Boolean, "obj_min_conf": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def windows_filename(length: float, stride: float) -> str:
    return f"windows_W{length:g}_S{stride:g}.parquet"


def windows_for_video(video_dir: Path, length: float, stride: float, min_window: float,
                      heartbeat_s: float, min_conf: float) -> pl.DataFrame:
    meta = json.loads((video_dir / "meta.json").read_text())
    return build_windows(
        meta["video_id"], meta["duration"],
        pl.read_parquet(video_dir / "frames.parquet"),
        pl.read_parquet(video_dir / "detections.parquet"),
        length, stride, min_window, heartbeat_s, min_conf,
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build time windows from stored perception tables.")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--window", type=float, help="window length W in seconds (default: config)")
    ap.add_argument("--stride", type=float, help="stride S in seconds (default: config)")
    ap.add_argument("--model", help="detector whose outputs to use (default: perception.detector.model)")
    args = ap.parse_args(argv)

    s = load_settings()
    w = s.windows.model_copy(update={k: v for k, v in
                                     (("length_s", args.window), ("stride_s", args.stride)) if v})
    w = type(w).model_validate(w.model_dump())  # re-run validation (stride <= length)
    base = perception_root(s, args.model)
    start_run(s.paths.runs, run_folder("perception", "windows", base.name, grid_tag(w.length_s, w.stride_s),
                                        args.split), "windows")
    entries = load_videos(s, args.split, args.videos)
    name = windows_filename(w.length_s, w.stride_s)
    total, missing = 0, []
    for e in entries:
        d = video_dir(s, e.video_id, args.model)
        if not (d / "meta.json").exists():
            missing.append(e.video_id)
            continue
        df = windows_for_video(d, w.length_s, w.stride_s, w.min_window_s, s.gate.heartbeat_s,
                               s.gate.detector.min_conf)
        write_parquet_atomic(df, d / name)
        total += df.height
        log.info("%s: %d windows (%d heartbeat) -> %s", e.video_id, df.height,
                 int(df["is_heartbeat"].sum()), name)
    log.info("%d videos, %d windows (W=%g S=%g)", len(entries) - len(missing), total,
             w.length_s, w.stride_s)
    if missing:
        log.error("no perception outputs (run perceive first): %s", missing)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
