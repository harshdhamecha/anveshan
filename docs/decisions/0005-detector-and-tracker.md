# 0005: Detector and tracker for stage 1 (YOLO11 + ByteTrack, on every sampled frame)

- **Date:** 2026-12-09
- **Status:** Accepted

## Context

Stage 1 of indexing turns each video into per-frame signals: motion, detected objects and
tracks. A later gate uses them to decide which windows go to the vision model. Detection and
tracking need to be:

- fast enough that the vision-model stage, not perception, sets the indexing time;
- able to produce stable per-video track IDs (`track_person` depends on them);
- quick to build: this is one stage of a portfolio project.

## Decision

- **Detector:** Ultralytics **YOLO11m** (`perception.detector.model: yolo11m.pt`), COCO
  classes, all classes stored at `store_conf >= 0.25`. Gates apply their own, stricter
  threshold (`gate.detector.min_conf`, default 0.4) later.
- **Tracker:** Ultralytics' built-in **ByteTrack**. We call `BYTETracker` directly instead of
  `model.track()`, for three reasons:
  1. `model.track()` keeps only the boxes the tracker returns, so unmatched and low-score
     detections would be lost. We want every detection >= 0.25, with a nullable `track_id`.
  2. Frames come from our own PyAV sampler, with real PTS timestamps.
  3. "Reset between videos" becomes explicit: a new tracker per video, so IDs restart at 1.
     This is tested.
- **Detection runs at `track_low_thresh` (0.1)** so ByteTrack's second matching stage can use weak
  boxes to keep tracks alive through partial occlusion. Only boxes >= 0.25 are stored.
- **Lost-track buffer:** in ultralytics 8.4.230, `BYTETracker` sets
  `max_frames_lost = track_buffer`, with **no frame-rate scaling** (read in the installed
  `ultralytics/trackers/byte_tracker.py`). Earlier ByteTrack code scaled it by `frame_rate / 30`;
  that is from memory and was not checked against an older release. The buffer counts tracker
  updates, i.e. sampled frames. We
  therefore set `track_buffer = round(lost_track_s * sample_fps) = round(2 s * 5) = 10`. The code
  computes it; it is not stored in `configs/trackers/bytetrack_5fps.yaml`, so the two can't
  disagree. The default of 30 would have kept lost tracks alive for 6 s at 5 fps.
- **Run the detector on every sampled frame**, not only on frames with motion.

## Why every sampled frame

ByteTrack matches by box overlap between consecutive updates. Skipping frames without motion would
create large, uneven gaps, breaking track IDs exactly when people stand still. That is when
`track_person` matters most. The cost is small, measured on the 32 dev videos (67 min,
320x240, RTX 5070 Ti, batch 16, imgsz 640):

| Step | Wall time | Throughput (s of video / s) |
|---|---|---|
| Overlay-mask pass (decode at 5 fps, grayscale) | 5.8 s | 691 |
| Decode (5 fps, BGR) | 2.6 s | 1532 |
| Motion (diff + MOG2) | 17.1 s | 235 |
| **Detection + tracking (YOLO11m)** | **86.3 s** | **46.6** |
| Whole stage | 112.2 s | 35.8 |

So the whole 3.9-hour eval set (see 0004) needs about 6.5 minutes of perception. Model size on 3
dev videos (12 min), detection + tracking only:

| Model | s video / s | frames / s | detections >= 0.25 per frame | peak GPU memory |
|---|---|---|---|---|
| YOLO11m | 45.4 | 227 | 7.89 | 1.2 GB |
| YOLO11l | 38.6 | 193 | 8.96 | 1.6 GB |

YOLO11l costs about 15% more time for about 14% more boxes. Whether those boxes are useful (small
or distant people) or noise is not measured yet. Switching is one config value and a re-run
(about 2 minutes on dev).

## Licence

Ultralytics YOLO and its trackers are **AGPL-3.0**. That is fine for a public, open-source
portfolio repository. If Anveshan were offered as a hosted product, AGPL would require
publishing the whole service's source, or buying an Ultralytics commercial licence.

## Alternative considered

- **RT-DETRv2 or D-FINE** (Hugging Face `transformers`, Apache-2.0) for detection, plus
  **`supervision`'s ByteTrack** (MIT) for tracking. Permissive licences and comparable accuracy,
  but more wiring: batching, post-processing, class maps, tracker glue.
- **When to switch:** if the project becomes a product or is used inside a closed codebase, or if
  the detector turns out to be the accuracy bottleneck in the eval. The stage is built so that
  only `ingest/detect.py` would change. The stored tables (`detections.parquet`,
  `tracks.parquet`) do not depend on Ultralytics.

## Consequences

- `lap` (ByteTrack's assignment solver) is a declared dependency. Ultralytics' runtime pip
  auto-install is disabled (`YOLO_AUTOINSTALL=false`), because it had silently installed `lap`
  outside `uv.lock`.
- Track IDs are unique per video but not contiguous: ByteTrack reserves an ID for every tentative
  track, including ones never confirmed.
- ByteTrack matches across classes, so a track's class can flip; `tracks.parquet` stores the
  majority class.
- Results depend on the model file. Its SHA-256 is part of the stage config hash in each
  `meta.json`, so changing weights invalidates the cache.

## Interview note

Library defaults are tuned for 30 fps video. At 5 fps, "keep a lost track for 30 frames" means 6
seconds, not 2. The installed Ultralytics has no frame-rate argument at all, so a setting copied
from a tutorial or an older version would silently mean something else. Reading the installed
source, not the docs or memory, is what caught it.
