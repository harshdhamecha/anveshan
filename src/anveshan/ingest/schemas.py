"""Table schemas for stage-1 perception outputs.

Kept in one place so the writer (perceive), the derived steps (windows, gate) and the tests agree
on column names and types. Later stages (index/) define their own event schema.
"""

import polars as pl

# One row per sampled frame. diff_* are null on the first frame (no previous frame to compare).
FRAMES_SCHEMA = {
    "frame_idx": pl.Int32,  # index among sampled frames, 0..n-1
    "src_frame_idx": pl.Int32,  # index among all decoded frames (helps cut clips / debug)
    "t": pl.Float64,  # seconds from stream start, from the frame's PTS
    "diff_mean": pl.Float32,
    "diff_frac": pl.Float32,
    "mog2_frac": pl.Float32,
    "mog2_warmup": pl.Boolean,
    "n_detections": pl.Int32,  # stored detections (conf >= perception.detector.store_conf)
}

# One row per stored detection. track_id is null when ByteTrack did not assign the box to a track.
DETECTIONS_SCHEMA = {
    "frame_idx": pl.Int32,
    "t": pl.Float64,
    "track_id": pl.Int32,
    "class_id": pl.Int16,
    "class_name": pl.String,
    "conf": pl.Float32,
    "x1": pl.Float32,
    "y1": pl.Float32,
    "x2": pl.Float32,
    "y2": pl.Float32,
}

# One row per track, summarised from the stored detections that carry that track_id.
TRACKS_SCHEMA = {
    "track_id": pl.Int32,
    "class_name": pl.String,  # majority class (ByteTrack matches across classes)
    "first_t": pl.Float64,
    "last_t": pl.Float64,
    "n_frames": pl.Int32,
    "mean_conf": pl.Float32,
}

# Per-class object stats inside one window (one list element per class seen in the video).
CLASS_STAT = pl.Struct({"class_name": pl.String, "max_count": pl.Int32, "n_frames": pl.Int32})


def empty(schema: dict) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)
