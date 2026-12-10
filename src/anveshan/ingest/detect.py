"""YOLO detection plus ByteTrack tracking, driven frame by frame from our own sampler.

Why not `model.track()`: in ultralytics 8.4.230 it replaces each frame's results with only the
boxes the tracker returns, so unmatched or low-score detections disappear. We want every
detection >= store_conf, with track_id where ByteTrack assigned one. So we call
`model.predict()` on batches of frames and feed each frame's boxes to a BYTETracker that we own.
That also makes "reset between videos" explicit: a new tracker per video.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from anveshan.config import PerceptionSettings, Settings


def tracker_config(perception: PerceptionSettings) -> dict:
    """Repo tracker YAML + track_buffer derived from lost_track_s (see configs/trackers/)."""
    cfg = yaml.safe_load(Path(perception.tracker.config).read_text())
    if "track_buffer" in cfg:
        raise ValueError(
            "set perception.tracker.lost_track_s instead of track_buffer in the tracker YAML"
        )
    cfg["track_buffer"] = perception.track_buffer
    return cfg


class FrameTracker:
    """ByteTrack for one video. Create a new instance per video so IDs restart at 1."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.tracker = BYTETracker(args=IterableSimpleNamespace(**cfg))

    def update(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, orig_shape) -> np.ndarray:
        """Track one frame. Returns track ids aligned with the input boxes (-1 = no track)."""
        ids = np.full(len(conf), -1, dtype=np.int64)
        data = np.concatenate(
            [xyxy.reshape(-1, 4), conf.reshape(-1, 1), cls.reshape(-1, 1)], axis=1
        ).astype(np.float32)
        out = self.tracker.update(Boxes(data, orig_shape))
        # Rows are [x1, y1, x2, y2, track_id, score, cls, idx]; idx points into our input boxes
        # (refreshed on every match, verified in byte_tracker.py STrack.update/re_activate).
        for row in out:
            ids[int(row[7])] = int(row[4])
        return ids


@dataclass
class FrameDetections:
    xyxy: np.ndarray  # (N, 4) float32, pixels in the source frame
    conf: np.ndarray  # (N,)
    cls: np.ndarray  # (N,) int


class Detector:
    def __init__(self, settings: Settings):
        det = settings.perception.detector
        self.cfg = det
        self.weights = settings.paths.models / det.model
        if not self.weights.exists():
            raise FileNotFoundError(f"model weights not found: {self.weights}")
        self.model = YOLO(str(self.weights))
        self.names: dict[int, str] = self.model.names
        # Predict down to the tracker's low threshold: ByteTrack's second association stage uses
        # weak boxes to keep tracks alive through partial occlusion. We only *store* >= store_conf.
        trk = tracker_config(settings.perception)
        self.predict_conf = min(det.store_conf, float(trk["track_low_thresh"]))
        # Warm up once (CUDA context, cuDNN autotune) so the first video's timing is not inflated.
        self.detect([np.zeros((240, 320, 3), np.uint8)] * det.batch_size)

    def detect(self, frames_bgr: list[np.ndarray]) -> list[FrameDetections]:
        results = self.model.predict(
            frames_bgr, conf=self.predict_conf, imgsz=self.cfg.imgsz, device=self.cfg.device,
            verbose=False,
        )
        out = []
        for r in results:
            b = r.boxes.cpu().numpy()
            out.append(FrameDetections(b.xyxy.astype(np.float32), b.conf.astype(np.float32),
                                       b.cls.astype(np.int64)))
        return out
