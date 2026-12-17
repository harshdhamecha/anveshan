"""Stage 1, expensive pass: per-frame motion, detections and tracks for each video.

    uv run python -m anveshan.ingest.perceive --split dev [--videos ID ...] [--force]

Writes data/perception/<model>/<split>/<video_id>/{frames,detections,tracks}.parquet, overlay_mask.png and
meta.json. meta.json is written last and marks the video complete; a video is skipped when its
meta.json has the same stage config hash (use --force to recompute).
"""

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import cv2
import polars as pl

from anveshan.config import Settings, load_settings
from anveshan.ingest.decode import probe, sample_frames
from anveshan.ingest.detect import Detector, FrameTracker, tracker_config
from anveshan.ingest.motion import MotionComputer
from anveshan.ingest.overlay import build_overlay_mask, save_mask_png
from anveshan.ingest.runlog import (
    git_info,
    package_versions,
    perception_root,
    run_folder,
    start_run,
    video_dir,
    write_json_atomic,
    write_parquet_atomic,
)
from anveshan.ingest.schemas import DETECTIONS_SCHEMA, FRAMES_SCHEMA, TRACKS_SCHEMA
from anveshan.ingest.videos import VideoEntry, load_videos

log = logging.getLogger("anveshan.perceive")

META = "meta.json"


# ---------------------------------------------------------------- config hash


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_config(settings: Settings, video_id: str, weights_sha: str) -> dict:
    """Everything that can change this video's stage-1 outputs, and nothing else.

    Left out on purpose: detector.device and batch_size (speed only), other videos' manual
    overlay rectangles (so adding one for video A does not invalidate video B), and file paths
    (the tracker YAML is included by content).
    """
    p = settings.perception
    cfg = p.model_dump(mode="json", by_alias=True)
    cfg["detector"].pop("device")
    cfg["detector"].pop("batch_size")
    manual = cfg["overlay"].pop("manual")
    cfg["overlay"]["manual_rects"] = manual["global"] + manual["per_video"].get(video_id, [])
    cfg["tracker"] = tracker_config(p)
    cfg["detector"]["weights_sha256"] = weights_sha
    return cfg


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- one video


def tracks_table(dets: pl.DataFrame) -> pl.DataFrame:
    tracked = dets.filter(pl.col("track_id").is_not_null())
    if tracked.is_empty():
        return pl.DataFrame(schema=TRACKS_SCHEMA)
    # Majority class per track; ties -> higher summed confidence, then name (deterministic).
    majority = (
        tracked.group_by("track_id", "class_name")
        .agg(pl.len().alias("n"), pl.col("conf").sum().alias("s"))
        .sort(["track_id", "n", "s", "class_name"], descending=[False, True, True, False])
        .group_by("track_id", maintain_order=True)
        .first()
        .select("track_id", "class_name")
    )
    summary = tracked.group_by("track_id").agg(
        pl.col("t").min().alias("first_t"),
        pl.col("t").max().alias("last_t"),
        pl.col("frame_idx").n_unique().alias("n_frames"),
        pl.col("conf").mean().alias("mean_conf"),
    )
    return (
        summary.join(majority, on="track_id")
        .select(list(TRACKS_SCHEMA))
        .cast(TRACKS_SCHEMA)
        .sort("track_id")
    )


def process_video(entry: VideoEntry, settings: Settings, detector: Detector, cfg: dict,
                  cfg_hash: str, out_dir: Path) -> dict:
    p = settings.perception
    timings = {"overlay": 0.0, "decode": 0.0, "motion": 0.0, "detection": 0.0, "write": 0.0}
    t_start = time.perf_counter()
    stats = probe(entry.path)
    shape = (stats.height, stats.width)

    t0 = time.perf_counter()
    ov = build_overlay_mask(entry.path, entry.video_id, p.overlay, p.sample_fps, shape,
                            stats.duration)
    timings["overlay"] = time.perf_counter() - t0

    motion = MotionComputer(p.motion, ov.mask, shape)
    tracker = FrameTracker(cfg["tracker"])  # new tracker per video: IDs restart at 1
    store_conf = p.detector.store_conf
    names = detector.names

    frame_rows: dict[str, list] = {k: [] for k in FRAMES_SCHEMA if k != "n_detections"}
    det_rows: dict[str, list] = {k: [] for k in DETECTIONS_SCHEMA}
    n_dets: dict[int, int] = {}
    batch = []

    def flush():
        t1 = time.perf_counter()
        results = detector.detect([f.image for f in batch])
        for f, d in zip(batch, results):
            # Tracker sees everything >= track_low_thresh; we store >= store_conf.
            ids = tracker.update(d.xyxy, d.conf, d.cls, shape)
            keep = d.conf >= store_conf
            n_dets[f.idx] = int(keep.sum())
            for (x1, y1, x2, y2), c, k, tid in zip(d.xyxy[keep], d.conf[keep], d.cls[keep], ids[keep]):
                det_rows["frame_idx"].append(f.idx)
                det_rows["t"].append(f.t)
                det_rows["track_id"].append(int(tid) if tid >= 0 else None)
                det_rows["class_id"].append(int(k))
                det_rows["class_name"].append(names[int(k)])
                det_rows["conf"].append(float(c))
                for col, v in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)):
                    det_rows[col].append(float(v))
        batch.clear()
        timings["detection"] += time.perf_counter() - t1

    frames_iter = sample_frames(entry.path, p.sample_fps, stats=stats, fmt="bgr24")
    while True:
        t1 = time.perf_counter()
        f = next(frames_iter, None)
        timings["decode"] += time.perf_counter() - t1
        if f is None:
            break
        t1 = time.perf_counter()
        m = motion.update(cv2.cvtColor(f.image, cv2.COLOR_BGR2GRAY), f.t)
        for k, v in (("frame_idx", f.idx), ("src_frame_idx", f.src_idx), ("t", f.t),
                     ("diff_mean", m.diff_mean), ("diff_frac", m.diff_frac),
                     ("mog2_frac", m.mog2_frac), ("mog2_warmup", m.mog2_warmup)):
            frame_rows[k].append(v)
        timings["motion"] += time.perf_counter() - t1
        batch.append(f)
        if len(batch) >= p.detector.batch_size:
            flush()
    if batch:
        flush()

    t1 = time.perf_counter()
    frames = pl.DataFrame(frame_rows).with_columns(
        pl.col("frame_idx").replace_strict(n_dets, default=0).alias("n_detections")
    ).select(list(FRAMES_SCHEMA)).cast(FRAMES_SCHEMA)
    dets = pl.DataFrame(det_rows, schema=DETECTIONS_SCHEMA)
    tracks = tracks_table(dets)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / META).unlink(missing_ok=True)  # incomplete until the new meta.json lands
    write_parquet_atomic(frames, out_dir / "frames.parquet")
    write_parquet_atomic(dets, out_dir / "detections.parquet")
    write_parquet_atomic(tracks, out_dir / "tracks.parquet")
    save_mask_png(out_dir / "overlay_mask.png", ov)
    timings["write"] = time.perf_counter() - t1
    timings["total"] = time.perf_counter() - t_start

    meta = {
        "video_id": entry.video_id,
        "category": entry.category,
        "split": entry.split,
        "source_path": str(entry.path),
        "width": stats.width,
        "height": stats.height,
        "container_fps": stats.container_fps,
        # Container metadata can be wrong (seen on a synthetic VFR file: 0.92 s reported, frames
        # to 1.11 s). Windows use `duration`, which never cuts off decoded frames.
        "duration": max(stats.duration, stats.last_t or 0.0),
        "duration_meta": stats.duration,
        "last_frame_t": stats.last_t,
        "n_frames_decoded": stats.n_decoded,
        "n_frames_sampled": stats.n_sampled,
        "decode_errors": stats.errors,
        "n_detections": dets.height,
        "n_tracked_detections": int(dets["track_id"].is_not_null().sum()),
        "n_tracks": tracks.height,
        "overlay": {
            "found": bool(ov.auto_boxes),
            "auto_boxes": [list(b) for b in ov.auto_boxes],
            "manual_rects": [list(b) for b in ov.manual],
            "masked_frac": float(ov.mask.mean()) if ov.mask.size else 0.0,
            "candidates": ov.box_scores,
        },
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
        "stage_config_hash": cfg_hash,
        "stage_config": cfg,
        "model_file": p.detector.model,
        "git": git_info(),
        "packages": package_versions(),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_json_atomic(meta, out_dir / META)
    return meta


# ---------------------------------------------------------------- CLI


def check_gpu_free() -> None:
    """Refuse to run next to vLLM, which reserves ~92% of GPU memory."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader"], capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"nvidia-smi failed ({e}); is the GPU available?")
    busy = [line for line in out.splitlines() if "vllm" in line.lower() or "python" in line.lower()]
    if any("vllm" in line.lower() for line in busy):
        sys.exit(f"vLLM is running on the GPU; stop it first:\n{out}")
    if busy:
        log.warning("other GPU processes are running:\n%s", out)


SUMMARY_COLS = [
    ("video_id", lambda m: m["video_id"]),
    ("category", lambda m: m["category"]),
    ("duration_s", lambda m: round(m["duration"], 1)),
    ("frames", lambda m: m["n_frames_sampled"]),
    ("errors", lambda m: len(m["decode_errors"])),
    ("det_per_frame", lambda m: round(m["n_detections"] / max(1, m["n_frames_sampled"]), 2)),
    ("tracks", lambda m: m["n_tracks"]),
    ("overlay", lambda m: "yes" if m["overlay"]["found"] or m["overlay"]["manual_rects"] else "no"),
    ("t_overlay", lambda m: m["timings_s"]["overlay"]),
    ("t_decode", lambda m: m["timings_s"]["decode"]),
    ("t_motion", lambda m: m["timings_s"]["motion"]),
    ("t_detect", lambda m: m["timings_s"]["detection"]),
    ("t_total", lambda m: m["timings_s"]["total"]),
]


def summarize(metas: list[dict], run_dir: Path) -> None:
    if not metas:
        return
    df = pl.DataFrame({name: [f(m) for m in metas] for name, f in SUMMARY_COLS})
    df.write_csv(run_dir / "summary.csv")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        log.info("per-video summary:\n%s", df)
    video_s = df["duration_s"].sum()
    lines = [f"{len(metas)} videos, {video_s / 60:.1f} min of video"]
    for step in ("overlay", "decode", "motion", "detect", "total"):
        wall = df[f"t_{step}"].sum()
        lines.append(f"  {step:8s} {wall:7.1f} s wall  ->  {video_s / wall:7.1f} s video / s wall")
    log.info("throughput:\n%s", "\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1].strip())
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--videos", nargs="*", help="video ids (file stems); default: whole split")
    ap.add_argument("--force", action="store_true", help="recompute even if cached")
    ap.add_argument("--model", help="override perception.detector.model (e.g. yolo11l.pt)")
    args = ap.parse_args(argv)

    settings = load_settings()
    if args.model:
        settings.perception.detector.model = args.model
    base = perception_root(settings)
    run_dir = start_run(settings.paths.runs, run_folder("perception", "perceive", base.name, args.split), "perceive")
    entries = load_videos(settings, args.split, args.videos)
    log.info("split=%s videos=%d output=%s run=%s", args.split, len(entries), base / args.split, run_dir)

    check_gpu_free()
    detector = Detector(settings)
    weights_sha = _file_sha256(detector.weights)
    log.info("model=%s predict_conf=%.2f track_buffer=%d", settings.perception.detector.model,
             detector.predict_conf, settings.perception.track_buffer)

    metas, failed = [], []
    t_run = time.perf_counter()
    for i, entry in enumerate(entries, 1):
        out_dir = video_dir(settings, entry.video_id)
        cfg = stage_config(settings, entry.video_id, weights_sha)
        h = config_hash(cfg)
        meta_path = out_dir / META
        prefix = f"[{i}/{len(entries)}] {entry.video_id}"
        if not args.force and meta_path.exists():
            old = json.loads(meta_path.read_text())
            if old.get("stage_config_hash") == h:
                log.info("%s: cached (hash %s)", prefix, h)
                metas.append(old)
                continue
        if not entry.path.exists():
            log.error("%s: missing file %s", prefix, entry.path)
            failed.append(entry.video_id)
            continue
        log.info("%s: processing (%s)", prefix, entry.category)
        try:
            meta = process_video(entry, settings, detector, cfg, h, out_dir)
        except Exception:  # one bad video must not stop the run
            log.exception("%s: failed", prefix)
            failed.append(entry.video_id)
            continue
        metas.append(meta)
        ts = meta["timings_s"]
        log.info(
            "%s: done %.1fs video in %.1fs (overlay %.1f, decode %.1f, motion %.1f, detect %.1f), "
            "%d frames, %d dets, %d tracks, %d decode errors | elapsed %.0fs",
            prefix, meta["duration"], ts["total"], ts["overlay"], ts["decode"], ts["motion"],
            ts["detection"], meta["n_frames_sampled"], meta["n_detections"], meta["n_tracks"],
            len(meta["decode_errors"]), time.perf_counter() - t_run,
        )
    summarize(metas, run_dir)
    if failed:
        log.error("failed videos: %s", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
