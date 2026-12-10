"""Track ids must restart per video. Uses synthetic boxes, so no GPU or model is needed."""

import numpy as np

from anveshan.config import load_settings
from anveshan.ingest.detect import FrameTracker, tracker_config

SHAPE = (240, 320)


def run_video(tracker: FrameTracker, n_objects: int, frames: int = 5) -> set[int]:
    """Feed `n_objects` boxes moving slowly to the right; return the track ids seen."""
    ids = set()
    for k in range(frames):
        xyxy = np.array([[10 + 60 * j + k, 50, 50 + 60 * j + k, 120] for j in range(n_objects)],
                        np.float32)
        out = tracker.update(xyxy, np.full(n_objects, 0.9, np.float32),
                             np.zeros(n_objects, np.int64), SHAPE)
        ids |= {int(i) for i in out if i >= 0}
    return ids


def test_tracker_config_derives_track_buffer():
    s = load_settings()
    cfg = tracker_config(s.perception)
    assert cfg["track_buffer"] == round(s.perception.tracker.lost_track_s * s.perception.sample_fps)


def test_new_tracker_per_video_restarts_ids():
    cfg = tracker_config(load_settings().perception)
    first = run_video(FrameTracker(cfg), n_objects=3)
    second = run_video(FrameTracker(cfg), n_objects=2)
    assert first == {1, 2, 3}
    assert second == {1, 2}  # restarts at 1: ids are per video


def test_reused_tracker_would_carry_ids_over():
    """Control: the reset is what makes the test above pass (a shared tracker keeps counting)."""
    cfg = tracker_config(load_settings().perception)
    tracker = FrameTracker(cfg)
    run_video(tracker, n_objects=3)
    # far-away boxes so nothing matches the old tracks
    later = set()
    for k in range(5):
        out = tracker.update(np.array([[200 + k, 150, 240 + k, 230]], np.float32),
                             np.array([0.9], np.float32), np.array([0]), SHAPE)
        later |= {int(i) for i in out if i >= 0}
    assert later and min(later) > 3


def test_low_confidence_box_is_not_tracked():
    cfg = tracker_config(load_settings().perception)
    t = FrameTracker(cfg)
    for _ in range(3):
        ids = t.update(np.array([[10, 10, 50, 80], [200, 10, 230, 60]], np.float32),
                       np.array([0.9, 0.15], np.float32), np.array([0, 0]), SHAPE)
    assert ids[0] == 1 and ids[1] == -1  # below new_track_thresh: never starts a track
