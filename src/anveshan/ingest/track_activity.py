"""Stage 1c: per-(window, track) activity signals from the stored detections and tracks.

Computed in memory from data/perception/<model>/<video>/{detections,tracks,frames}.parquet (milliseconds
per video); nothing is written next to the Stage 1 tables. Every signal is relative to the object's own
size in the window, so one threshold means the same near and far from the camera and at any resolution.
The only percentiles are taken over ONE track's boxes in ONE window (to ignore a few outlier boxes);
nothing here looks at other windows or videos.

Signals per (window, track), from the track's boxes in the window with conf >= min_conf ("strong"):
- size   = sqrt(median width x median height)
- travel = p90 over the boxes of |centre - median centre| / size
- shape  = max over {width, height} of (p90 - p10) / median
- entry / exit: the track's first / last stored box falls in the window and is not the video's first /
  last sampled frame (an object already in view at the start did not "enter")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from anveshan.ingest.windows import EPS, window_frame_mask

SIGNAL_SCHEMA = {
    "video_id": pl.String, "window_idx": pl.Int32, "track_id": pl.Int32, "class_name": pl.String,
    "track_mean_conf": pl.Float64, "n_boxes": pl.Int32, "n_obs": pl.Int32,
    "size": pl.Float64, "width": pl.Float64, "height": pl.Float64,
    "travel": pl.Float64, "travel_w": pl.Float64, "shape": pl.Float64,
    "entry": pl.Boolean, "exit": pl.Boolean, "track_s": pl.Float64,
}


def box_signals(x1, y1, x2, y2) -> dict:
    """Size, travel and shape of one track's boxes in one window (arrays of equal length >= 1).

    travel_w is the same as travel but divided by the median width instead of sqrt(w x h), kept only
    to compare the two normalisations. Example: a 30 x 60 px standing person whose centre wanders by
    1-2 px has travel ~0.05; the same person walking 3 body widths has travel > 1.
    """
    x1, y1, x2, y2 = (np.asarray(a, dtype=float) for a in (x1, y1, x2, y2))
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    mw, mh = float(np.median(w)), float(np.median(h))
    size = float(np.sqrt(mw * mh))
    dist = np.hypot(cx - np.median(cx), cy - np.median(cy))
    p90 = float(np.percentile(dist, 90))
    spread = lambda v, m: float((np.percentile(v, 90) - np.percentile(v, 10)) / m) if m > 0 else float("nan")
    return {"size": size, "width": mw, "height": mh,
            "travel": p90 / size if size > 0 else float("nan"),
            "travel_w": p90 / mw if mw > 0 else float("nan"),
            "shape": max(spread(w, mw), spread(h, mh))}


def video_track_signals(perception_dir: Path, windows: pl.DataFrame, min_conf: float) -> pl.DataFrame:
    """One row per (window, track) with at least one stored box of that track in the window.

    windows: this video's Stage 1 windows table (video_id, window_idx, start, end). Frame membership uses
    Stage 1's own rule (half-open windows, the last one also owns its end frame). Geometry uses only boxes
    with conf >= min_conf (n_obs of them; signals are null below 2); n_boxes counts all stored boxes.
    The track's class is its majority class over the whole video (tracks.parquet).
    """
    d = Path(perception_dir)
    dets = pl.read_parquet(d / "detections.parquet").filter(pl.col("track_id").is_not_null())
    tracks = pl.read_parquet(d / "tracks.parquet")
    ft = pl.read_parquet(d / "frames.parquet")["t"]
    t_first, t_last = float(ft.min()), float(ft.max())
    info = {r["track_id"]: r for r in tracks.iter_rows(named=True)}
    t = dets["t"].to_numpy()
    tid = dets["track_id"].to_numpy()
    conf = dets["conf"].to_numpy()
    box = {c: dets[c].to_numpy() for c in ("x1", "y1", "x2", "y2")}
    last_idx = int(windows["window_idx"].max()) if windows.height else -1
    rows = []
    for w in windows.sort("window_idx").iter_rows(named=True):
        is_last = w["window_idx"] == last_idx
        m = window_frame_mask(t, w["start"], w["end"], is_last)
        for k in np.unique(tid[m]):
            sel = m & (tid == k)
            strong = sel & (conf >= min_conf)
            tr = info[int(k)]
            first_in = bool(window_frame_mask(np.array([tr["first_t"]]), w["start"], w["end"], is_last)[0])
            last_in = bool(window_frame_mask(np.array([tr["last_t"]]), w["start"], w["end"], is_last)[0])
            row = {"video_id": w["video_id"], "window_idx": w["window_idx"], "track_id": int(k),
                   "class_name": tr["class_name"], "track_mean_conf": float(tr["mean_conf"]),
                   "n_boxes": int(sel.sum()), "n_obs": int(strong.sum()),
                   "size": None, "width": None, "height": None, "travel": None, "travel_w": None, "shape": None,
                   "entry": first_in and tr["first_t"] > t_first + EPS,
                   "exit": last_in and tr["last_t"] < t_last - EPS,
                   "track_s": float(tr["last_t"] - tr["first_t"])}
            if strong.sum() >= 2:
                row.update(box_signals(*(box[c][strong] for c in ("x1", "y1", "x2", "y2"))))
            rows.append(row)
    return pl.DataFrame(rows, schema=SIGNAL_SCHEMA)


ACTIVITY_FIELDS = ("track_id", "class_name", "track_mean_conf", "n_obs", "size", "travel", "shape", "entry", "exit",
                   "track_s")
ACTIVITY_STRUCT = pl.Struct({k: SIGNAL_SCHEMA[k] for k in ACTIVITY_FIELDS})


def attach_track_activity(windows: pl.DataFrame, signals: pl.DataFrame, min_conf: float) -> pl.DataFrame:
    """Add `track_activity` (one struct per track in the window, [] if none) and `trk_min_conf` to a windows
    table, in memory. signals must come from video_track_signals(..., min_conf) for the same videos and grid;
    select_windows refuses a table whose trk_min_conf differs from the gate's (as with obj_min_conf)."""
    agg = (signals.group_by("video_id", "window_idx")
           .agg(pl.struct(*ACTIVITY_FIELDS).alias("track_activity")))
    empty = pl.lit([], dtype=pl.List(ACTIVITY_STRUCT))
    return (windows.join(agg, on=["video_id", "window_idx"], how="left")
            .with_columns(pl.when(pl.col("track_activity").is_null()).then(empty)
                          .otherwise(pl.col("track_activity")).alias("track_activity"),
                          pl.lit(float(min_conf)).alias("trk_min_conf")))


def with_track_activity(perception_dir_of, windows: pl.DataFrame, min_conf: float) -> pl.DataFrame:
    """Compute signals for every video in `windows` (perception_dir_of(video_id) -> Path) and attach them."""
    sig = [video_track_signals(perception_dir_of(v), g, min_conf)
           for (v,), g in windows.group_by("video_id", maintain_order=True)]
    signals = pl.concat(sig) if sig else pl.DataFrame(schema=SIGNAL_SCHEMA)
    return attach_track_activity(windows, signals, min_conf)
