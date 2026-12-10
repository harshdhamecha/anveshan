import numpy as np
import polars as pl
import pytest

from anveshan.ingest.schemas import DETECTIONS_SCHEMA, FRAMES_SCHEMA
from anveshan.ingest.windows import build_windows, heartbeat_flags, make_grid

# ---------------------------------------------------------------- grid (W=8, S=6, min 2)


def test_grid_normal_video():
    # starts 0, 6, 12, 18; last window [18, 20] is exactly min_window long -> kept
    assert make_grid(20, 8, 6, 2) == [(0, 8), (6, 14), (12, 20), (18, 20)]


def test_grid_duration_shorter_than_window():
    assert make_grid(5, 8, 6, 2) == [(0, 5)]


def test_grid_duration_multiple_of_stride():
    # start 18 is not earlier than the duration 18 -> no window starts there
    assert make_grid(18, 8, 6, 2) == [(0, 8), (6, 14), (12, 18)]


def test_grid_short_final_window_dropped():
    # [18, 19] is 1 s < 2 s -> dropped
    assert make_grid(19, 8, 6, 2) == [(0, 8), (6, 14), (12, 19)]


def test_grid_single_short_window_kept():
    assert make_grid(1.5, 8, 6, 2) == [(0, 1.5)]


def test_grid_empty_video():
    assert make_grid(0, 8, 6, 2) == []


def test_grid_float_stride_no_drift():
    # 0.1 * 30 = 3.0000000000000004 in floats; must not create a phantom window at 3.0
    grid = make_grid(3.0, 0.2, 0.1, 0.0)
    assert len(grid) == 30
    assert grid[-1][1] == 3.0


# ---------------------------------------------------------------- heartbeat


def test_heartbeat_picks_closest_start():
    starts = [0, 6, 12, 18, 24, 30, 36]
    # targets 0 and 30 (60 >= duration 40)
    assert heartbeat_flags(starts, 40, 30) == [True, False, False, False, False, True, False]


def test_heartbeat_tie_goes_to_earlier_window():
    starts = [0, 6, 12, 18]
    # targets 0, 9, 18; 9 is equally far from 6 and 12 -> 6
    assert heartbeat_flags(starts, 20, 9) == [True, True, False, True]


def test_heartbeat_target_beyond_last_start():
    # target 30 < duration 33 but the last start is 24 -> that window is flagged
    assert heartbeat_flags([0, 6, 12, 18, 24], 33, 30) == [True, False, False, False, True]


def test_heartbeat_no_windows():
    assert heartbeat_flags([], 10, 30) == []


# ---------------------------------------------------------------- aggregation


@pytest.fixture
def synthetic():
    # 9 frames at t = 0, 0.5, ..., 4.0; windows W=2 S=2 -> [0,2) and [2,4] (last includes 4.0)
    t = [i * 0.5 for i in range(9)]
    frames = pl.DataFrame({
        "frame_idx": list(range(9)),
        "src_frame_idx": [i * 15 for i in range(9)],
        "t": t,
        "diff_mean": [None, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "diff_frac": [None, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        "mog2_frac": [0.9, 0.9, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.5],
        "mog2_warmup": [True, True, False, False, False, False, False, False, False],
        "n_detections": [0] * 9,
    }, schema=FRAMES_SCHEMA)
    dets = pl.DataFrame({
        "frame_idx": [0, 0, 1, 1, 4, 4, 8],
        "t": [0.0, 0.0, 0.5, 0.5, 2.0, 2.0, 4.0],
        "track_id": [1, 2, 1, None, 3, 3, 5],
        "class_id": [0, 0, 0, 2, 0, 0, 2],
        "class_name": ["person", "person", "person", "car", "person", "person", "car"],
        "conf": [0.9, 0.5, 0.3, 0.8, 0.95, 0.6, 0.39],  # 0.3 and 0.39 are below min_conf 0.4
        "x1": [0.0] * 7, "y1": [0.0] * 7, "x2": [1.0] * 7, "y2": [1.0] * 7,
    }, schema=DETECTIONS_SCHEMA)
    return build_windows("v", 4.0, frames, dets, length=2, stride=2, min_window=0,
                         heartbeat_s=30, min_conf=0.4)


def test_aggregation_frames_per_window(synthetic):
    assert synthetic["n_frames"].to_list() == [4, 5]  # t=2.0 belongs to window 1 only


def test_aggregation_motion_stats(synthetic):
    w0, w1 = synthetic.row(0, named=True), synthetic.row(1, named=True)
    # window 0 diff_frac: first frame null -> [0.1, 0.2, 0.3]
    assert w0["diff_frac_max"] == pytest.approx(0.3)
    assert w0["diff_frac_mean"] == pytest.approx(0.2)
    assert w0["diff_frac_p90"] == pytest.approx(np.percentile([0.1, 0.2, 0.3], 90))
    # window 1 diff_mean: [4, 5, 6, 7, 8]
    assert w1["diff_mean_p90"] == pytest.approx(7.6)
    # MOG2 warm-up frames (0.9, 0.9) excluded: window 0 -> [0.1, 0.2]
    assert w0["mog2_frac_max"] == pytest.approx(0.2)
    assert w0["mog2_frac_mean"] == pytest.approx(0.15)


def test_aggregation_all_warmup_gives_null():
    frames = pl.DataFrame({
        "frame_idx": [0, 1], "src_frame_idx": [0, 1], "t": [0.0, 0.2],
        "diff_mean": [None, 1.0], "diff_frac": [None, 0.1], "mog2_frac": [0.5, 0.5],
        "mog2_warmup": [True, True], "n_detections": [0, 0],
    }, schema=FRAMES_SCHEMA)
    w = build_windows("v", 0.4, frames, pl.DataFrame(schema=DETECTIONS_SCHEMA), 8, 6, 2, 30, 0.4)
    row = w.row(0, named=True)
    assert row["mog2_frac_max"] is None and row["mog2_frac_p90"] is None
    assert row["diff_frac_max"] == pytest.approx(0.1)
    assert row["class_stats"] == [] and row["n_tracks"] == 0


def test_aggregation_class_stats_use_min_conf(synthetic):
    stats0 = {s["class_name"]: s for s in synthetic["class_stats"][0]}
    stats1 = {s["class_name"]: s for s in synthetic["class_stats"][1]}
    # window 0: frame 0 has 2 persons (0.9, 0.5); frame 1 person 0.3 is below 0.4; car 0.8
    assert stats0["person"] == {"class_name": "person", "max_count": 2, "n_frames": 1}
    assert stats0["car"] == {"class_name": "car", "max_count": 1, "n_frames": 1}
    # window 1: frame 4 has 2 persons; the car at 0.39 is below threshold -> 0
    assert stats1["person"] == {"class_name": "person", "max_count": 2, "n_frames": 1}
    assert stats1["car"] == {"class_name": "car", "max_count": 0, "n_frames": 0}


def test_aggregation_tracks(synthetic):
    # tracks are any stored detection (no min_conf); null track ids are ignored
    assert synthetic["track_ids"].to_list() == [[1, 2], [3, 5]]
    assert synthetic["n_tracks"].to_list() == [2, 2]
    assert synthetic["is_heartbeat"].to_list() == [True, False]
