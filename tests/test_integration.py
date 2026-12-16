"""Whole stage on one real short dev video, written to a temp folder.

Skipped when the GPU, the model weights or the video are not available.
"""

import json

import polars as pl
import pytest

from anveshan.config import load_settings
from anveshan.ingest.schemas import DETECTIONS_SCHEMA, FRAMES_SCHEMA, TRACKS_SCHEMA
from anveshan.ingest.videos import load_videos

VIDEO_ID = "Stealing091_x264"  # 20 s, the shortest dev video


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    settings = load_settings()
    if not (settings.paths.models / settings.perception.detector.model).exists():
        pytest.skip("model weights not downloaded")
    entry = load_videos(settings, "dev", [VIDEO_ID])[0]
    if not entry.path.exists():
        pytest.skip(f"video missing: {entry.path}")

    from anveshan.ingest.detect import Detector
    from anveshan.ingest.perceive import (
        _file_sha256,
        config_hash,
        process_video,
        stage_config,
    )

    detector = Detector(settings)
    cfg = stage_config(settings, VIDEO_ID, _file_sha256(detector.weights))
    out = tmp_path_factory.mktemp("perception") / VIDEO_ID
    meta = process_video(entry, settings, detector, cfg, config_hash(cfg), out)
    return out, meta, settings


def test_files_exist(outputs):
    out, _, _ = outputs
    for name in ("frames.parquet", "detections.parquet", "tracks.parquet", "meta.json",
                 "overlay_mask.png"):
        assert (out / name).is_file(), name
    assert not list(out.glob(".*tmp*")), "temp files left behind"


def test_schemas(outputs):
    out, _, _ = outputs
    assert pl.read_parquet(out / "frames.parquet").schema == pl.Schema(FRAMES_SCHEMA)
    assert pl.read_parquet(out / "detections.parquet").schema == pl.Schema(DETECTIONS_SCHEMA)
    assert pl.read_parquet(out / "tracks.parquet").schema == pl.Schema(TRACKS_SCHEMA)


def test_timestamps(outputs):
    out, meta, settings = outputs
    frames = pl.read_parquet(out / "frames.parquet")
    t = frames["t"]
    assert (t.diff().drop_nulls() > 0).all()
    assert t.min() >= 0 and t.max() <= meta["duration"]
    # ~sample_fps frames per second of video
    assert abs(frames.height - meta["duration"] * settings.perception.sample_fps) <= 2
    dets = pl.read_parquet(out / "detections.parquet")
    assert dets["t"].is_in(t.implode()).all()
    assert (dets["conf"] >= settings.perception.detector.store_conf).all()
    counts = dets.group_by("frame_idx").len()
    joined = frames.join(counts, on="frame_idx", how="left").fill_null(0)
    assert (joined["n_detections"] == joined["len"]).all()


def test_tracks_consistent(outputs):
    out, meta, _ = outputs
    tracks = pl.read_parquet(out / "tracks.parquet")
    assert tracks.height == meta["n_tracks"] > 0
    assert (tracks["first_t"] <= tracks["last_t"]).all()
    assert tracks["track_id"].min() >= 1


def test_meta(outputs):
    out, meta, _ = outputs
    on_disk = json.loads((out / "meta.json").read_text())
    assert on_disk["stage_config_hash"] == meta["stage_config_hash"]
    for key in ("timings_s", "git", "packages", "model_file", "decode_errors", "overlay"):
        assert key in on_disk
    assert on_disk["stage_config"]["tracker"]["track_buffer"] == 10


def test_windows_and_gate(outputs):
    out, meta, settings = outputs
    from anveshan.ingest.gate import gate_input, select_windows
    from anveshan.ingest.windows import windows_for_video

    w = windows_for_video(out, 8, 6, 2, settings.gate.heartbeat_s, settings.gate.detector.min_conf)
    # duration 19.97 s: [0,8] [6,14] [12,19.97]; [18,19.97] is 1.97 s < 2 s -> dropped
    assert w.height == 3
    assert w["n_frames"].sum() >= meta["n_frames_sampled"]
    sel = select_windows(gate_input(w, settings.gate, lambda v: out), settings.gate)
    assert sel.height == w.height and sel["keep"].dtype == pl.Boolean
