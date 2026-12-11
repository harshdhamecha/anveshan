"""Stage 1, gate: decide which windows go to the vision model.

    uv run python -m anveshan.ingest.gate --split dev [--mode detector] [--all-modes]

`select_windows` is a pure function of a windows table and a GateSettings, so different gates
can be compared in milliseconds. The CLI prints a descriptive summary only (kept/total and the
reasons); it does not compare anything to ground truth.
"""

import argparse
import logging
import sys
import typing

import polars as pl

from anveshan.config import GateMode, GateSettings, load_settings
from anveshan.ingest.runlog import grid_tag, perception_root, start_run
from anveshan.ingest.videos import load_videos
from anveshan.ingest.windows import windows_filename

log = logging.getLogger("anveshan.gate")

MODES: tuple[str, ...] = typing.get_args(GateMode)


def motion_pass(gate: GateSettings) -> pl.Expr:
    # A null statistic (e.g. MOG2 when every frame is warm-up) never passes.
    return pl.col(gate.motion.signal).fill_null(float("-inf")) > gate.motion.threshold


def detector_pass(gate: GateSettings) -> pl.Expr:
    classes = gate.detector.classes
    return (
        pl.col("class_stats")
        .list.eval(
            pl.element().struct.field("class_name").is_in(classes)
             & (pl.element().struct.field("n_frames") >= gate.detector.min_frames)
        )
        .list.any()
        .fill_null(False)
    )


def select_windows(windows: pl.DataFrame, gate: GateSettings) -> pl.DataFrame:
    """Return a copy of `windows` with `keep` (bool) and `keep_reason` (str or null) added.

    keep_reason: "all" (mode none), "motion", "detector", "motion+detector", or "heartbeat" for
    windows kept only because of the heartbeat. The input frame is not modified.
    """
    if windows.height and "obj_min_conf" in windows.columns:
        built = windows["obj_min_conf"].unique().to_list()
        if built != [gate.detector.min_conf]:
            # Object counts are baked into the windows table at build time.
            raise ValueError(
                f"windows were built with detector min_conf {built}, gate wants "
                f"{gate.detector.min_conf}; rebuild windows (fast) with the new value"
            )
    if gate.mode == "none":
        return windows.with_columns(pl.lit(True).alias("keep"), pl.lit("all").alias("keep_reason"))

    if gate.mode == "motion":
        primary, reason = motion_pass(gate), "motion"
    elif gate.mode == "detector":
        primary, reason = detector_pass(gate), "detector"
    else:
        primary, reason = motion_pass(gate) & detector_pass(gate), "motion+detector"

    heartbeat = pl.col("is_heartbeat") if gate.heartbeat else pl.lit(False)
    return windows.with_columns(primary.alias("_primary"), heartbeat.alias("_hb")).with_columns(
        (pl.col("_primary") | pl.col("_hb")).alias("keep"),
        pl.when(pl.col("_primary")).then(pl.lit(reason))
        .when(pl.col("_hb")).then(pl.lit("heartbeat"))
        .otherwise(None).alias("keep_reason"),
    ).drop("_primary", "_hb")


def summary(selected: pl.DataFrame) -> pl.DataFrame:
    """Per-video counts: total, kept, share kept, and kept windows by reason."""
    by_reason = (
        selected.filter("keep").group_by("video_id", "keep_reason").len()
        .pivot(on="keep_reason", index="video_id", values="len")
    )
    out = selected.group_by("video_id", maintain_order=True).agg(
        pl.len().alias("windows"), pl.col("keep").sum().alias("kept")
    ).with_columns((pl.col("kept") / pl.col("windows")).round(3).alias("share"))
    return out.join(by_reason, on="video_id", how="left").fill_null(0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Apply the window gate and summarise it.")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--signal", help="gate.motion.signal override")
    ap.add_argument("--threshold", type=float, help="gate.motion.threshold override")
    ap.add_argument("--no-heartbeat", action="store_true")
    ap.add_argument("--window", type=float)
    ap.add_argument("--stride", type=float)
    ap.add_argument("--model", help="detector whose outputs to use (default: perception.detector.model)")
    ap.add_argument("--all-modes", action="store_true", help="also print share kept per mode")
    args = ap.parse_args(argv)

    s = load_settings()
    g = s.gate.model_dump()
    if args.mode:
        g["mode"] = args.mode
    if args.signal:
        g["motion"]["signal"] = args.signal
    if args.threshold is not None:
        g["motion"]["threshold"] = args.threshold
    if args.no_heartbeat:
        g["heartbeat"] = False
    gate = GateSettings.model_validate(g)
    W = args.window or s.windows.length_s
    S = args.stride or s.windows.stride_s
    base = perception_root(s, args.model)
    start_run(s.paths.runs, "gate", base.name, grid_tag(W, S))

    frames, missing = [], []
    for e in load_videos(s, args.split, args.videos):
        p = base / e.video_id / windows_filename(W, S)
        if p.exists():
            frames.append(pl.read_parquet(p))
        else:
            missing.append(e.video_id)
    if missing:
        log.error("no %s for %s; run anveshan.ingest.windows first", windows_filename(W, S), missing)
        return 1
    windows = pl.concat(frames)

    sel = select_windows(windows, gate)
    per_video = summary(sel)
    log.info("gate: mode=%s heartbeat=%s motion=%s>%g detector=%s min_frames=%d min_conf=%g | W=%g S=%g",
             gate.mode, gate.heartbeat, gate.motion.signal, gate.motion.threshold,
             gate.detector.classes, gate.detector.min_frames, gate.detector.min_conf, W, S)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        log.info("per video:\n%s", per_video)
        reasons = sel.filter("keep")["keep_reason"].value_counts().sort("keep_reason")
        log.info("overall: %d windows, %d kept (%.1f%%)\nby reason:\n%s", sel.height,
                 int(sel["keep"].sum()), 100 * sel["keep"].mean(), reasons)
        if args.all_modes:
            rows = []
            for mode in MODES:
                for hb in ((False,) if mode == "none" else (False, True)):
                    gm = gate.model_copy(update={"mode": mode, "heartbeat": hb})
                    k = select_windows(windows, gm)["keep"]
                    rows.append({"mode": mode, "heartbeat": hb, "kept": int(k.sum()),
                                 "share": round(float(k.mean()), 3)})
            log.info("all modes (same thresholds):\n%s", pl.DataFrame(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
