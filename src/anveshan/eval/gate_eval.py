"""Gate evaluation: how many UCA events each gate setting keeps vs how much it skips.

    uv run python -m anveshan.eval.gate_eval --split dev --grids 8/6 4/3 \\
        --detectors yolo11m yolo11l --sweep configs/sweeps/gate_v1.yaml \\
        [--debug-setting ID ...] [--videos ID ...] [--no-images] [--allow-test]

Reads only Stage 1 outputs (data/perception/<model>/<video>/) and UCA annotations. A variant is
one grid (window length W / stride S) x one detector model. For every variant the same sweep of
gate settings is run through Stage 1's own select_windows, and each setting is scored by:

- recall@tau: share of events with at least tau of their seconds inside kept windows
- skip rate: share of windows dropped (pooled over all videos); kept seconds for cross-grid cost
- grid ceiling: recall with mode `none` (losses caused by the grid itself, not the gate)

The tool reports; it never picks a gate. Outputs go to runs/gate/sweep/<sweep file stem>/<split>/<timestamp>_<git short hash>/.
"""

import argparse
import datetime
import hashlib
import json
import logging
import sys
import time
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.config import (
    MOTION_COLUMNS,
    GateSettings,
    Settings,
    WindowsSettings,
    load_settings,
)
from anveshan.eval import gate_metrics as gm
from anveshan.eval.gate_sweep import (
    USES_DETECTOR,
    USES_MOTION,
    USES_TRACK,
    effective_params,
    expand_sweep,
    load_sweep,
    param_hash,
    resolve,
    resolve_thresholds,
    table_min_conf,
)
from anveshan.eval.uca import build_events, checks_summary, load_uca
from anveshan.ingest.gate import select_windows
from anveshan.ingest.runlog import (
    git_info,
    package_versions,
    perception_root,
    run_folder,
    start_run,
    video_dir,
    write_json_atomic,
)
from anveshan.ingest.videos import VideoEntry, load_videos, video_list_path
from anveshan.ingest.windows import windows_filename, windows_for_video

log = logging.getLogger("anveshan.gate_eval")

VARIANT = ["grid", "detector_model"]
FLOAT_PRECISION = 6


# ---------------------------------------------------------------- small helpers


def parse_grid(text: str) -> tuple[float, float]:
    """'8/6' -> (8.0, 6.0): window length W / stride S in seconds (validated like windows:)."""
    try:
        w, s = (float(x) for x in text.split("/"))
    except ValueError:
        raise ValueError(f"grid must look like W/S, e.g. 8/6; got {text!r}") from None
    WindowsSettings(length_s=w, stride_s=s, min_window_s=0)  # raises if stride > length
    return w, s


def grid_label(w: float, s: float) -> str:
    return f"{w:g}/{s:g}"


def grid_slug(grid: str) -> str:
    w, s = grid.split("/")
    return f"W{w}_S{s}"


def model_file(name: str) -> str:
    """Accept 'yolo11m' or 'yolo11m.pt'; perception folders use the stem."""
    return name if name.endswith(".pt") else f"{name}.pt"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def timed(timings: dict, step: str):
    t0 = time.perf_counter()
    yield
    timings[step] = round(time.perf_counter() - t0, 2)
    log.info("step %s: %.2f s", step, timings[step])


def write_csv(df: pl.DataFrame, path: Path) -> None:
    # CSV has no list type: join lists with ";" so the files open cleanly in a spreadsheet.
    lists = [c for c, t in df.schema.items() if isinstance(t, pl.List)]
    df = df.with_columns(pl.col(c).cast(pl.List(pl.String)).list.join(";") for c in lists)
    df.write_csv(path, float_precision=FLOAT_PRECISION)


# ---------------------------------------------------------------- Stage 1 inputs


def check_stage1(settings: Settings, models: list[str], video_ids: list[str]) -> tuple[dict, dict]:
    """Per model: the one stage-1 config hash shared by all videos, and decoded durations.

    Stops (SystemExit) if outputs are missing or a model's videos disagree on the hash: mixing
    perception configs inside one variant would make its numbers meaningless.
    """
    hashes, durations = {}, {}
    for m in models:
        base = perception_root(settings, m)
        missing = [v for v in video_ids if not (video_dir(settings, v, m) / "meta.json").exists()]
        if missing:
            raise SystemExit(
                f"no Stage 1 outputs for {m} in {base} for {missing}. Run:\n"
                f"  uv run python -m anveshan.ingest.perceive --split <split> --model {m}"
            )
        metas = {v: json.loads((video_dir(settings, v, m) / "meta.json").read_text()) for v in video_ids}
        by_hash: dict[str, list[str]] = {}
        for v, meta in metas.items():
            by_hash.setdefault(meta["stage_config_hash"], []).append(v)
        if len(by_hash) > 1:
            raise SystemExit(f"{m}: videos have different stage-1 config hashes: {by_hash}")
        hashes[Path(m).stem] = next(iter(by_hash))
        for v, meta in metas.items():
            if v in durations and abs(durations[v] - meta["duration"]) > 1e-6:
                log.warning("%s: decoded duration differs between models (%.3f vs %.3f)",
                            v, durations[v], meta["duration"])
            durations.setdefault(v, meta["duration"])
    return hashes, durations


def load_tables(settings: Settings, model: str, grid: tuple[float, float], video_ids: list[str],
                confs: set[float], with_tracks: bool = False) -> dict[float, pl.DataFrame]:
    """Window tables for one variant, one per detector min_conf.

    Object counts are baked into a windows table at its build min_conf, and select_windows refuses
    any other value, so each min_conf in the sweep gets its own table, built in memory with
    Stage 1's windows_for_video (milliseconds; nothing is written). The on-disk table is used as a
    consistency check: if rebuilding it gives something different, it is stale and we warn.
    """
    w, s = grid
    name = windows_filename(w, s)
    per_conf: dict[float, list[pl.DataFrame]] = {c: [] for c in confs}
    built_missing, stale = [], []
    for v in video_ids:
        d = video_dir(settings, v, model)

        def build(conf: float, d: Path = d) -> pl.DataFrame:
            return windows_for_video(d, w, s, settings.windows.min_window_s,
                                     settings.gate.heartbeat_s, conf)

        tables = {c: build(c) for c in confs}
        disk = d / name
        if disk.exists():
            on_disk = pl.read_parquet(disk)
            c = float(on_disk["obj_min_conf"][0]) if on_disk.height else None
            if c is not None:
                rebuilt = tables[c] if c in tables else build(c)
                if not rebuilt.equals(on_disk):
                    stale.append(v)
        else:
            built_missing.append(v)
        for c, t in tables.items():
            per_conf[c].append(t)
    if built_missing:
        log.info("%s %s: no %s on disk for %d videos; built in memory with Stage 1's "
                 "windows_for_video: %s", Path(model).stem, grid_label(w, s), name,
                 len(built_missing), built_missing)
    if stale:
        log.warning("%s %s: on-disk %s differs from a rebuild with the current config for %s "
                    "(stale? rerun anveshan.ingest.windows). Using the rebuilt tables.",
                    Path(model).stem, grid_label(w, s), name, stale)
    out = {c: pl.concat(ts) for c, ts in per_conf.items()}
    if with_tracks:  # Stage 1c mode `track`: per-track activity, computed in memory at the same min_conf
        from anveshan.ingest.track_activity import with_track_activity

        out = {c: with_track_activity(lambda v: video_dir(settings, v, model), df, c) for c, df in out.items()}
    return out


# ---------------------------------------------------------------- scoring one setting


def score(sel: pl.DataFrame, events: pl.DataFrame, tau: float, full_tol: float) -> tuple[dict, pl.DataFrame]:
    """Headline numbers for one (variant, setting) and the per-event coverage table."""
    kept = sel.filter("keep").select("video_id", "start", "end")
    cov = gm.coverage_table(events, kept)
    stats = gm.recall_stats(cov["covered"], cov["duration"], tau, full_tol)
    n_kept = int(sel["keep"].sum())
    stats.update(
        macro_recall=gm.macro_recall(cov, tau),
        skip_rate=gm.skip_rate(n_kept, sel.height),
        kept_windows=n_kept,
        total_windows=sel.height,
        kept_seconds=gm.kept_seconds(sel["start"], sel["end"], sel["keep"]),
    )
    return stats, cov


def breakdowns(sel: pl.DataFrame, cov: pl.DataFrame, tau: float) -> tuple[pl.DataFrame, ...]:
    """Per-category, per-duration-bucket and per-video tables for one (variant, setting)."""
    found = (pl.col("coverage") >= tau - gm.EPS)
    lost = (pl.col("covered") <= gm.EPS)
    win_by_cat = sel.group_by("category").agg(pl.len().alias("total_windows"),
                                               pl.col("keep").sum().alias("kept_windows"))
    per_cat = (
        cov.group_by("category").agg(pl.len().alias("events"), found.mean().alias("recall"),
                                     lost.mean().alias("lost_rate"))
        .join(win_by_cat, on="category", how="full", coalesce=True)
        .with_columns((1 - pl.col("kept_windows") / pl.col("total_windows")).alias("skip_rate"))
        .with_columns(pl.col("events").fill_null(0))
        .sort("category")
    )
    per_dur = cov.group_by("duration_bucket").agg(
        pl.len().alias("events"), found.mean().alias("recall"), lost.mean().alias("lost_rate"))
    per_vid = (
        sel.group_by("video_id", "category").agg(pl.len().alias("total_windows"),
                                                  pl.col("keep").sum().alias("kept_windows"))
        .with_columns((1 - pl.col("kept_windows") / pl.col("total_windows")).alias("skip_rate"))
        .join(cov.group_by("video_id").agg(pl.len().alias("events"), found.sum().alias("covered"),
                                           lost.sum().alias("lost")),
              on="video_id", how="left")
        .with_columns(pl.col("events", "covered", "lost").fill_null(0))
        .sort("video_id")
    )
    return per_cat, per_dur, per_vid


def class_summary(stats) -> str:
    """'car=3/12fr; person=1/2fr': per class seen at min_conf, max count in one frame / frames."""
    if not stats:
        return ""
    parts = [f"{c['class_name']}={c['max_count']}/{c['n_frames']}fr"
             for c in stats if c["n_frames"] > 0]
    return "; ".join(parts)


def per_event_rows(sel: pl.DataFrame, cov: pl.DataFrame, tau: float) -> pl.DataFrame:
    """One row per event with why-was-it-dropped context (debug settings only).

    kept_window_ids/reasons: kept windows overlapping the event. best_win_*: the window (kept or
    not) with the largest overlap, and its signals, so a lost event can be explained from the
    numbers: was the motion below threshold, were the objects missing, was it a heartbeat?
    """
    by_video = {v: g.sort("start") for (v,), g in sel.group_by("video_id")}
    rows = []
    for e in cov.iter_rows(named=True):
        w = by_video.get(e["video_id"])
        row = {k: e[k] for k in ("video_id", "category", "event_idx", "start", "end", "duration",
                                 "sentence", "coverage", "covered")}
        row["found"] = e["coverage"] >= tau - gm.EPS
        row["lost"] = e["covered"] <= gm.EPS
        if w is None:
            rows.append(row)
            continue
        s, en = w["start"].to_numpy(), w["end"].to_numpy()
        overlap = (np.minimum(en, e["end"]) - np.maximum(s, e["start"])) > gm.EPS
        keep = w["keep"].to_numpy()
        hit = w.filter(pl.Series(overlap & keep))
        row["kept_window_ids"] = hit["window_idx"].to_list()
        row["kept_window_reasons"] = hit["keep_reason"].to_list()
        i = gm.best_overlap_window(e["start"], e["end"], s, en)
        if i is not None:
            b = w.row(i, named=True)
            row.update(best_win_idx=b["window_idx"], best_win_start=b["start"], best_win_end=b["end"],
                       best_win_kept=b["keep"], best_win_reason=b["keep_reason"],
                       best_win_heartbeat=b["is_heartbeat"],
                       best_win_classes=class_summary(b["class_stats"]),
                       **{f"best_win_{c}": b[c] for c in MOTION_COLUMNS})
        rows.append(row)
    schema_hint = {"kept_window_ids": pl.List(pl.Int32), "kept_window_reasons": pl.List(pl.String)}
    return pl.DataFrame(rows, schema_overrides=schema_hint, infer_schema_length=None)


# ---------------------------------------------------------------- main


def sweep_runs_folder(sweep: Path, split: str) -> str:
    """runs/gate/sweep/<sweep file stem>/<split>/: one folder of runs per sweep file."""
    return run_folder("gate", "sweep", Path(sweep).stem, split)


def build_parser(ge) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Gate recall vs skip rate against UCA annotations.")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", action="store_true",
                    help="required with --split test; test results must not influence the gate choice")
    ap.add_argument("--grids", nargs="+", default=ge.grids, help="W/S in seconds, e.g. 8/6 4/3")
    ap.add_argument("--detectors", nargs="+", default=ge.detectors, help="e.g. yolo11m yolo11l")
    ap.add_argument("--sweep", type=Path, default=ge.sweep)
    ap.add_argument("--debug-setting", nargs="+", default=[], metavar="ID",
                    help="extra settings that get per-event tables and timelines")
    ap.add_argument("--videos", nargs="+", help="restrict to these video ids (quick debugging)")
    ap.add_argument("--no-images", action="store_true", help="skip all plotting")
    return ap


def main(argv=None) -> int:
    t_start = time.perf_counter()
    settings = load_settings()
    ge = settings.eval.gate_eval
    if ge is None:
        print("eval.gate_eval is missing from the config", file=sys.stderr)
        return 2
    args = build_parser(ge).parse_args(argv)
    if args.split == "test" and not args.allow_test:
        print("refusing --split test without --allow-test: test results must not influence the "
              "gate choice", file=sys.stderr)
        return 2

    run_dir = start_run(settings.paths.runs, sweep_runs_folder(args.sweep, args.split), "gate_eval")
    run_id = run_dir.name
    test_warning = None
    if args.split == "test":
        test_warning = ("EVALUATING ON TEST: report only; do not use these numbers to choose or "
                        "tune the gate.")
        log.warning(test_warning)
    log.info("run %s -> %s", run_id, run_dir)
    timings: dict[str, float] = {}
    tau, full_tol, edges = ge.recall_tau, ge.full_tolerance_s, ge.duration_buckets_s
    grids = {grid_label(*parse_grid(g)): parse_grid(g) for g in args.grids}
    models = [model_file(m) for m in args.detectors]
    default_gate = settings.gate

    # ---- videos, Stage 1 hashes, UCA
    with timed(timings, "inputs"):
        entries: list[VideoEntry] = load_videos(settings, args.split, args.videos)
        split_ids = [e.video_id for e in load_videos(settings, args.split)]
        video_ids = [e.video_id for e in entries]
        category = {e.video_id: e.category for e in entries}
        # Motion thresholds always come from *all dev* windows, so test (or a --videos subset)
        # is evaluated with exactly the same settings as the full dev run.
        dev_ids = [e.video_id for e in load_videos(settings, "dev")]
        stage1_hashes, durations = check_stage1(settings, models, sorted(set(video_ids) | set(dev_ids)))
        for m, h in stage1_hashes.items():
            log.info("stage-1 config hash %s: %s (all %d videos)", m, h, len(set(video_ids) | set(dev_ids)))

        ann_path = getattr(ge.annotations, args.split)
        uca = load_uca(ann_path)
        example = next((v for v in video_ids if v in uca), None)
        if example:
            log.info("UCA example entry %s: %s", example, json.dumps(uca[example])[:600])
        events, checks = build_events(uca, category, durations, split_ids, ge.duration_mismatch_s, edges)
        events = events.with_columns(
            pl.col("duration").map_elements(lambda d: gm.duration_bucket(d, edges),
                                            return_dtype=pl.String).alias("duration_bucket"))
        write_json_atomic(checks, run_dir / "data_checks.json")
        for line in checks_summary(checks):
            log.info("data check: %s", line)
        for kind in ("excluded_end_le_start", "excluded_outside_video_after_clip", "clipped_to_video"):
            for ev in checks[kind]["events"]:
                log.warning("%s: %s", kind, ev)
        if checks["videos_missing_in_uca"]:
            log.warning("videos with no UCA entry (no events, windows still count toward skip "
                        "rate): %s", checks["videos_missing_in_uca"])
        if checks["uca_entries_without_split_video"]:
            log.warning("UCA entries with no %s video: %s", args.split,
                        checks["uca_entries_without_split_video"])
        for mm in checks["duration_mismatch_videos"]:
            log.warning("duration mismatch (timestamps may not line up): %s", mm)

    # ---- sweep and window tables
    with timed(timings, "windows"):
        sweep, sweep_sha = load_sweep(args.sweep)
        specs = expand_sweep(sweep, default_gate)
        confs = {table_min_conf(s, default_gate) for s in specs}
        log.info("sweep %s: %d settings per variant; detector min_conf tables: %s",
                 args.sweep, len(specs), sorted(confs))
        unknown = [d for d in args.debug_setting if d not in {s.setting_id for s in specs}]
        if unknown:
            raise SystemExit(f"--debug-setting: unknown setting ids {unknown}")
        tables: dict[tuple[str, str], dict[float, pl.DataFrame]] = {}
        cat_df = pl.DataFrame({"video_id": list(category), "category": list(category.values())})
        for g, wg in grids.items():
            for m in models:
                t = load_tables(settings, m, wg, video_ids, confs,
                                with_tracks=any(s.mode in USES_TRACK for s in specs))
                tables[(g, Path(m).stem)] = {c: df.join(cat_df, on="video_id", how="left")
                                             for c, df in t.items()}
        # Percentile thresholds per grid from all dev windows (motion is detector-independent).
        thresholds = {}
        base_conf = default_gate.detector.min_conf
        for g, wg in grids.items():
            if args.split == "dev" and not args.videos:
                dev_windows = tables[(g, Path(models[0]).stem)][base_conf]
            else:
                dev_windows = load_tables(settings, models[0], wg, dev_ids, {base_conf})[base_conf]
            thresholds[g] = resolve_thresholds(dev_windows, specs)
            log.info("grid %s motion thresholds (percentile of %d dev windows): %s", g,
                     dev_windows.height,
                     {f"{k[0]}@q{k[1]:g}": round(v, 5) for k, v in sorted(thresholds[g].items())})

    # ---- score every (variant, setting)
    with timed(timings, "sweep"):
        rows, cat_rows, dur_rows, vid_rows = [], [], [], []
        resolved: dict[tuple[str, str, str], GateSettings] = {}
        for (g, m), by_conf in tables.items():
            default_params = effective_params(resolve(next(s for s in specs if s.setting_id == "default"),
                                                      thresholds[g], default_gate)) \
                if any(s.setting_id == "default" for s in specs) else None
            for spec in specs:
                gate = resolve(spec, thresholds[g], default_gate)
                resolved[(g, m, spec.setting_id)] = gate
                sel = select_windows(by_conf[table_min_conf(spec, default_gate)], gate)
                stats, cov = score(sel, events, tau, full_tol)
                key = {"grid": g, "detector_model": m, "setting_id": spec.setting_id}
                rows.append({
                    **key, "param_hash": param_hash(gate), "mode": spec.mode,
                    "heartbeat": gate.heartbeat if spec.mode != "none" else None,
                    "signal": gate.motion.signal if spec.mode in USES_MOTION else None,
                    "quantile": spec.quantile,
                    "threshold": gate.motion.threshold if spec.mode in USES_MOTION else None,
                    "min_conf": gate.detector.min_conf if spec.mode in USES_DETECTOR else None,
                    "min_frames": gate.detector.min_frames if spec.mode in USES_DETECTOR else None,
                    "class_set": spec.class_set,
                    "classes": ",".join(gate.detector.classes) if spec.mode in USES_DETECTOR
                    else (",".join(gate.track.classes) if spec.mode in USES_TRACK else None),
                    **({"min_conf": gate.track.min_conf, "min_obs": spec.min_obs, "travel_min": spec.travel_min,
                        "shape_min": spec.shape_min, "shape_min_size_px": spec.shape_min_size_px,
                        "entry_min_track_s": spec.entry_min_track_s} if spec.mode in USES_TRACK else {}),
                    **stats,
                    "is_default": spec.setting_id == "default" or effective_params(gate) == default_params,
                })
                pc, pd_, pv = breakdowns(sel, cov, tau)
                cat_rows.append(pc.with_columns(**{k: pl.lit(v) for k, v in key.items()}))
                dur_rows.append(pd_.with_columns(**{k: pl.lit(v) for k, v in key.items()}))
                vid_rows.append(pv.with_columns(**{k: pl.lit(v) for k, v in key.items()}))
        settings_df = pl.DataFrame(rows, infer_schema_length=None)

    # ---- best at target, ceilings, consistency checks
    best = gm.best_at_target(settings_df, ge.targets, VARIANT)
    best_for = (best.filter(pl.col("setting_id").is_not_null())
                .group_by(*VARIANT, "setting_id")
                .agg(pl.col("target").sort().cast(pl.String).str.join(";").alias("best_for")))
    settings_df = (settings_df.join(best_for, on=[*VARIANT, "setting_id"], how="left")
                   .with_columns(pl.col("best_for").fill_null(""))
                   .sort(["grid", "detector_model", "recall", "setting_id"],
                         descending=[False, False, True, False]))
    ceilings = (settings_df.filter(pl.col("setting_id") == "none")
                .select(*VARIANT, "recall", "recall_any", "recall_full", "lost_rate"))
    for (g,), c in ceilings.group_by("grid", maintain_order=True):
        if c["recall"].n_unique() > 1:
            log.warning("grid %s: ceiling differs between detector models: %s", g, c.to_dicts())
    motion_match = motion_consistency(settings_df)

    # ---- debug settings: per-event tables (+ timelines)
    debug_ids = {}
    for (g, m) in tables:
        ids = {"default"} if any(s.setting_id == "default" for s in specs) else set()
        ids |= set(best.filter((pl.col("grid") == g) & (pl.col("detector_model") == m)
                               & pl.col("setting_id").is_not_null())["setting_id"].to_list())
        ids |= set(args.debug_setting)
        debug_ids[(g, m)] = sorted(ids)
    with timed(timings, "per_event"):
        ev_frames, debug_data = [], {}
        spec_by_id = {s.setting_id: s for s in specs}
        for (g, m), ids in debug_ids.items():
            for sid in ids:
                gate = resolved[(g, m, sid)]
                sel = select_windows(tables[(g, m)][table_min_conf(spec_by_id[sid], default_gate)], gate)
                _, cov = score(sel, events, tau, full_tol)
                pe = per_event_rows(sel, cov, tau)
                ev_frames.append(pe.with_columns(grid=pl.lit(g), detector_model=pl.lit(m),
                                                 setting_id=pl.lit(sid)))
                debug_data[(g, m, sid)] = (sel, cov, gate)
        per_event = (pl.concat(ev_frames, how="diagonal_relaxed") if ev_frames else pl.DataFrame())
        if per_event.height:
            first = [*VARIANT, "setting_id"]
            per_event = per_event.select(first + [c for c in per_event.columns if c not in first])
            lost_events = per_event.filter("lost").sort([*VARIANT, "setting_id", "category", "video_id"])
        else:
            lost_events = per_event

    # ---- write tables
    with timed(timings, "write"):
        recall_name = f"recall@{tau:g}"
        ren = {"recall": recall_name}
        write_csv(settings_df.rename(ren), run_dir / "settings.csv")
        best_cols = [*VARIANT, "target", "setting_id", "mode", "recall", "macro_recall", "recall_any",
                     "recall_full", "lost_rate", "skip_rate", "kept_windows", "total_windows",
                     "kept_seconds", "is_default", "note"]
        best_out = (best.select([c for c in best_cols if c in best.columns])
                    .join(ceilings.select(*VARIANT, pl.col("recall").alias("grid_ceiling")), on=VARIANT,
                          how="left"))
        write_csv(best_out.rename(ren), run_dir / "best_at_target.csv")
        order = [*VARIANT, "setting_id"]
        for name, frames in (("per_category", cat_rows), ("per_duration", dur_rows), ("per_video", vid_rows)):
            df = pl.concat(frames, how="diagonal_relaxed")
            df = df.select(order + [c for c in df.columns if c not in order])
            if "recall" in df.columns:
                df = df.rename(ren)
            write_csv(df.sort(order), run_dir / f"{name}.csv")
        if per_event.height:
            write_csv(per_event.rename({"found": f"found@{tau:g}"}), run_dir / "per_event.csv")
            write_csv(lost_events.rename({"found": f"found@{tau:g}"}), run_dir / "lost_events.csv")

    # ---- images
    if not args.no_images:
        with timed(timings, "plots"):
            from anveshan.eval import gate_plots

            per_cat_df = pl.concat(cat_rows, how="diagonal_relaxed")
            for (g, m) in tables:
                gate_plots.tradeoff(
                    settings_df.filter((pl.col("grid") == g) & (pl.col("detector_model") == m)),
                    best.filter((pl.col("grid") == g) & (pl.col("detector_model") == m)),
                    ge.targets, tau, f"{g} grid, {m}",
                    run_dir / f"tradeoff_{grid_slug(g)}_{m}.png")
            gate_plots.per_category(per_cat_df, best, 0.98 if 0.98 in ge.targets else ge.targets[0],
                                    tau, run_dir / "per_category.png")
            for (g, m, sid), (sel, cov, gate) in debug_data.items():
                out = run_dir / "timelines" / f"{grid_slug(g)}_{m}" / sid
                for v in video_ids:
                    gate_plots.timeline(
                        video_id=v, category=category[v], grid=g, model=m, setting_id=sid,
                        perception_dir=video_dir(settings, v, model_file(m)),
                        windows=sel.filter(pl.col("video_id") == v),
                        events=cov.filter(pl.col("video_id") == v),
                        gate=gate, default_gate=default_gate, tau=tau,
                        sentence_chars=ge.timeline_sentence_chars, duration=durations[v],
                        out_path=out / f"{v}.png",
                    )

    # ---- manifest + summary
    runtime = round(time.perf_counter() - t_start, 2)
    manifest = {
        "run_id": run_id, "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "git": git_info(), "argv": sys.argv[1:] if argv is None else argv, "split": args.split,
        "test_warning": test_warning, "variants": [{"grid": g, "detector_model": m} for g, m in tables],
        "videos": video_ids, "sweep_file": str(args.sweep), "sweep_sha256": sweep_sha,
        "n_settings_per_variant": len(specs), "debug_settings": {f"{g} {m}": ids for (g, m), ids in debug_ids.items()},
        "motion_thresholds": {g: {f"{k[0]}@q{k[1]:g}": v for k, v in t.items()} for g, t in thresholds.items()},
        "uca_file": str(ann_path), "uca_sha256": file_sha256(ann_path),
        "video_list_file": str(video_list_path()), "video_list_sha256": file_sha256(video_list_path()),
        "stage1_config_hash": stage1_hashes,
        "config": settings.model_dump(mode="json"),
        "packages": {**package_versions(), **{p: _ver(p) for p in ("matplotlib", "pyyaml", "pydantic")}},
        "timings_s": timings, "runtime_s": runtime,
    }
    write_json_atomic(manifest, run_dir / "manifest.json")
    summary = summary_md(run_id, args, checks, settings_df, best_out, ceilings, per_cat_rows=cat_rows,
                         tau=tau, motion_match=motion_match, test_warning=test_warning, runtime=runtime,
                         n_settings=len(specs), thresholds=thresholds, stage1=stage1_hashes)
    (run_dir / "summary.md").write_text(summary)
    log.info("summary:\n%s", summary)
    log.info("done in %.1f s -> %s", runtime, run_dir / "summary.md")
    return 0


def _ver(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def motion_consistency(settings_df: pl.DataFrame) -> dict:
    """Motion-only settings ignore detections, so their numbers must match across detector models."""
    out = {}
    mot = settings_df.filter(pl.col("mode").is_in(["none", "motion"]))
    for (g,), grp in mot.group_by("grid", maintain_order=True):
        piv = grp.group_by("setting_id").agg(
            pl.col("recall").n_unique().alias("r"), pl.col("skip_rate").n_unique().alias("s"),
            pl.col("recall_full").n_unique().alias("f"))
        diff = piv.filter((pl.col("r") > 1) | (pl.col("s") > 1) | (pl.col("f") > 1))["setting_id"].to_list()
        out[g] = {"identical": not diff, "differing_settings": sorted(diff)}
        if diff:
            log.warning("grid %s: motion-only settings differ across detector models: %s", g, diff)
        else:
            log.info("grid %s: motion-only results identical across detector models", g)
    return out


def _f(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def summary_md(run_id, args, checks, settings_df, best_out, ceilings, per_cat_rows, tau,
               motion_match, test_warning, runtime, n_settings, thresholds, stage1) -> str:
    L = [f"# Gate evaluation {run_id}", ""]
    if test_warning:
        L += [f"**{test_warning}**", ""]
    L += [(f"split `{args.split}`, {checks['videos_selected']} videos, {checks['events_used']} events, "
          f"{n_settings} settings × {settings_df.select(VARIANT).unique().height} variants, "
          f"runtime {runtime:.0f} s. Stage 1 hashes: {stage1}."), "",
          "**Data checks:** " + " · ".join(checks_summary(checks)[1:3]), "",
          ("**Metrics.** "
          f"*recall@{tau:g}*: share of events with ≥{tau:g} of their seconds inside kept windows. "
          "*recall_any*: share with any covered second. *lost*: share with none (can never be "
          "captioned). *macro*: mean of per-category recalls. *skip*: share of windows dropped, "
          "pooled. *kept s*: seconds sent to the VLM (overlap counted; compare grids with this). "
          "*ceiling*: recall with no gate (losses due to the grid itself)."), ""]
    L += ["**Grid ceilings** (mode none): " + "; ".join(
        f"{g} {m}: {_f(r)} (full {_f(f)}, lost {_f(lo)})"
        for g, m, r, _, f, lo in ceilings.iter_rows()), ""]
    L += ["**Best at target** (highest skip with recall ≥ T)", "",
          "| grid | model | T | setting | recall | macro | lost | skip | kept s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in best_out.iter_rows(named=True):
        if r.get("setting_id") is None:
            L.append(f"| {r['grid']} | {r['detector_model']} | {r['target']} | *{r['note']}* | | | | | |")
        else:
            L.append(f"| {r['grid']} | {r['detector_model']} | {r['target']} | `{r['setting_id']}` | "
                     f"{_f(r['recall'])} | {_f(r['macro_recall'])} | {_f(r['lost_rate'])} | "
                     f"{_f(r['skip_rate'])} | {r['kept_seconds']:.0f} |")
    L += ["", "**Default setting** (`gate:` in default.yaml): " + "; ".join(
        f"{r['grid']} {r['detector_model']}: recall {_f(r['recall'])}, lost {_f(r['lost_rate'])}, "
        f"skip {_f(r['skip_rate'])}"
        for r in settings_df.filter(pl.col("setting_id") == "default").iter_rows(named=True)), ""]
    per_cat = pl.concat(per_cat_rows, how="diagonal_relaxed")
    worst = []
    for r in best_out.filter(pl.col("target") == 0.98).iter_rows(named=True):
        sid = r.get("setting_id") or "default"
        pc = per_cat.filter((pl.col("grid") == r["grid"]) & (pl.col("detector_model") == r["detector_model"])
                            & (pl.col("setting_id") == sid) & (pl.col("events") > 0)).sort("recall").head(3)
        worst.append(f"{r['grid']} {r['detector_model']} (`{sid}`): " + ", ".join(
            f"{c} {_f(x, 2)}" for c, x in pc.select("category", "recall").iter_rows()))
    L += ["**Worst 3 categories** (recall at the best@0.98 setting): " + "; ".join(worst), ""]
    L += ["**Motion-only identical across detectors:** " + ", ".join(
        f"{g}: {'yes' if v['identical'] else 'NO ' + str(v['differing_settings'])}"
        for g, v in motion_match.items())]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
