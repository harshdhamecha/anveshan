"""Stage 1c: track-activity gate (detector + tracker + heartbeat, no pixel motion).

    uv run python -m anveshan.eval.track_gate signals    # Part A: signals, sanity table, distributions, preview
    uv run python -m anveshan.eval.track_gate compare    # Parts B-C: busy/quiet keep rates, Stage 1b reproduction, shortlist
    uv run python -m anveshan.eval.track_gate failures   # Part E: why the track gates lose events (after gate_impact metrics)
    uv run python -m anveshan.eval.track_gate report     # summary.md in the latest runs/gate/impact/track/metrics/ run

Signals come from anveshan.ingest.track_activity (object-relative: body sizes, never dataset quantiles).
Busy / quiet windows use Stage 3c's label-based split (busy = overlaps a UCA event by >= min(1 s, duration)).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.config import ROOT, Settings, load_settings
from anveshan.eval.gate_impact import impact_runs_folder
from anveshan.ingest.runlog import (
    git_info,
    grid_tag,
    newest_run,
    run_folder,
    start_run,
    video_dir,
    write_json_atomic,
)
from anveshan.ingest.track_activity import box_signals, video_track_signals
from anveshan.ingest.videos import load_videos

log = logging.getLogger("anveshan.track_gate")


def _grid(s: Settings) -> tuple[float, float]:
    W, S = (float(x) for x in s.eval.track_gate.grid.split("/"))
    return W, S


def stage1_windows(s: Settings, vids: list[str]) -> pl.DataFrame:
    tg = s.eval.track_gate
    gt = grid_tag(*_grid(s))
    return pl.concat([pl.read_parquet(video_dir(s, v, tg.detector) / f"windows_{gt}.parquet") for v in vids])


def all_signals(s: Settings, windows: pl.DataFrame, min_conf: float) -> pl.DataFrame:
    det = s.eval.track_gate.detector
    return pl.concat([video_track_signals(video_dir(s, v, det), g, min_conf)
                      for (v,), g in windows.group_by("video_id", maintain_order=True)])


def class_group(groups: dict[str, list[str]]) -> pl.Expr:
    e = pl.lit(None, dtype=pl.String)
    for name, classes in reversed(list(groups.items())):
        e = pl.when(pl.col("class_name").is_in(classes)).then(pl.lit(name)).otherwise(e)
    return e.alias("group")


def old_displacement(x1, y1, x2, y2) -> float:
    """The hand measurement in the prompt (section 2): max distance of the centre from its FIRST position /
    median width, over all stored boxes. Kept only to reproduce that table."""
    x1, y1, x2, y2 = (np.asarray(a, dtype=float) for a in (x1, y1, x2, y2))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return float(np.hypot(cx - cx[0], cy - cy[0]).max() / np.median(x2 - x1))


def sanity_table(s: Settings) -> pl.DataFrame:
    tg = s.eval.track_gate
    rows = []
    for c in tg.sanity_cases:
        d = pl.read_parquet(video_dir(s, c.video_id, tg.detector) / "detections.parquet").filter(
            (pl.col("track_id") == c.track_id) & (pl.col("t") >= c.start) & (pl.col("t") < c.end)).sort("t")
        strong = d.filter(pl.col("conf") >= tg.min_conf)
        b = lambda df: [df[k].to_numpy() for k in ("x1", "y1", "x2", "y2")]
        sig = box_signals(*b(strong)) if strong.height >= 2 else {}
        rows.append({"label": c.label, "video_id": c.video_id, "track_id": c.track_id,
                     "interval": f"{c.start:g}-{c.end:g}", "boxes": d.height, "strong_boxes": strong.height,
                     "size_px": sig.get("size"), "old_max_disp_widths": old_displacement(*b(d)) if d.height else None,
                     "travel": sig.get("travel"), "travel_by_width": sig.get("travel_w"), "shape": sig.get("shape")})
    return pl.DataFrame(rows)


def window_max(sig: pl.DataFrame, tg, busy: set) -> pl.DataFrame:
    """Per (window, class group): the largest travel and shape over the group's qualifying tracks (what a
    gate compares with its threshold), and whether the group has an entry/exit of a long-enough track."""
    q = sig.with_columns(class_group(tg.class_groups)).filter(pl.col("group").is_not_null())
    ok = q.filter(pl.col("n_obs") >= tg.min_obs)
    shp = pl.when(pl.col("size") >= tg.min_shape_size_px).then(pl.col("shape")).otherwise(None)
    a = ok.group_by("video_id", "window_idx", "group").agg(pl.col("travel").max().alias("max_travel"),
                                                           shp.max().alias("max_shape"))
    ent = (q.filter((pl.col("entry") | pl.col("exit")) & (pl.col("track_s") >= tg.min_track_s)
                    & (pl.col("track_mean_conf") >= tg.min_conf))
           .group_by("video_id", "window_idx", "group").agg(pl.len().alias("entries_exits")))
    out = a.join(ent, on=["video_id", "window_idx", "group"], how="full", coalesce=True).with_columns(
        pl.col("entries_exits").fill_null(0))
    return out.with_columns(pl.Series("busy", [(v, i) in busy for v, i in zip(out["video_id"], out["window_idx"])]))


def preview(wm: pl.DataFrame, windows: pl.DataFrame, busy: set, tg) -> pl.DataFrame:
    """Share of busy / quiet windows a rule would mark active (people + vehicles, no heartbeat). A preview
    for choosing the sweep grid; Part B measures coverage and recall properly."""
    allw = set(windows.select("video_id", "window_idx").iter_rows())
    quiet = allw - busy
    per_w = wm.group_by("video_id", "window_idx").agg(pl.col("max_travel").max(), pl.col("max_shape").max(),
                                                      pl.col("entries_exits").sum())
    rows = []

    def add(rule: str, expr: pl.Expr) -> None:
        act = set(per_w.filter(expr).select("video_id", "window_idx").iter_rows())
        rows.append({"rule": rule, "busy_active": len(act & busy) / len(busy), "quiet_active": len(act & quiet) / len(quiet),
                     "windows_active": len(act) / len(allw)})

    add("any tracked person/vehicle with >= min_obs boxes (presence)", pl.lit(True) & pl.col("max_travel").is_not_null())
    for tv in tg.preview_travel:
        add(f"travel >= {tv:g}", pl.col("max_travel") >= tv)
    for sh in tg.preview_shape:
        add(f"shape >= {sh:g} (size >= {tg.min_shape_size_px:g} px)", pl.col("max_shape") >= sh)
    add("entry/exit (track >= min_track_s)", pl.col("entries_exits") > 0)
    for tv in tg.preview_travel:
        for sh in tg.preview_shape:
            add(f"travel >= {tv:g} or shape >= {sh:g} or entry/exit",
                (pl.col("max_travel") >= tv) | (pl.col("max_shape") >= sh) | (pl.col("entries_exits") > 0))
    return pl.DataFrame(rows)


def cmd_signals(s: Settings, args) -> int:
    from anveshan.eval.caption_metrics import load_events
    from anveshan.eval.gate_impact import busy_windows
    from anveshan.eval.track_gate_plots import distributions

    tg = s.eval.track_gate
    run = start_run(s.paths.runs, SIGNALS_RUNS, "track_gate")
    vids = [e.video_id for e in load_videos(s, tg.split)]
    windows = stage1_windows(s, vids)
    sig = all_signals(s, windows, tg.min_conf)
    sig.write_parquet(run / "signals.parquet")
    events, _ = load_events(s)
    busy = busy_windows(events, windows, s.eval.caption_metrics.min_overlap_s)

    # 1. sanity table (prompt section 2)
    san = sanity_table(s)
    san.write_csv(run / "sanity.csv")

    # 2. distributions (window-level max per class group, busy vs quiet)
    wm = window_max(sig, tg, busy)
    wm.write_csv(run / "window_max.csv")
    distributions(wm, tg, run / "distributions.png")

    # 3. preview of keep rates
    pv = preview(wm, windows, busy, tg)
    pv.write_csv(run / "preview.csv")

    # 4. tracks, short tracks, entries/exits
    sg = sig.with_columns(class_group(tg.class_groups)).filter(pl.col("group").is_not_null())
    tr = sg.unique(["video_id", "track_id"]).select("video_id", "track_id", "group", "track_s", "track_mean_conf")
    ee = sg.filter(pl.col("entry") | pl.col("exit"))
    ids = []
    for gname in tg.class_groups:
        t_g, e_g = tr.filter(pl.col("group") == gname), ee.filter(pl.col("group") == gname)
        ids.append({"group": gname, "tracks": t_g.height,
                    "tracks_shorter_than_min_track_s": t_g.filter(pl.col("track_s") < tg.min_track_s).height,
                    "tracks_per_video_median": float(t_g.group_by("video_id").len()["len"].median() or 0),
                    "tracks_per_video_max": int(t_g.group_by("video_id").len()["len"].max() or 0),
                    "entry_exit_window_pairs": e_g.height,
                    "of_which_short_tracks": e_g.filter(pl.col("track_s") < tg.min_track_s).height})
    IDS = pl.DataFrame(ids)
    IDS.write_csv(run / "tracks_and_entries.csv")

    # 5. shape jitter on still objects, by box size
    still = sg.filter((pl.col("n_obs") >= tg.min_obs) & (pl.col("travel") < 0.1))
    buckets = [0, 16, 32, 64, 1e9]
    lab = ["<16 px", "16-32 px", "32-64 px", ">=64 px"]
    jit = []
    for lo, hi, name in zip(buckets[:-1], buckets[1:], lab):
        b = still.filter((pl.col("size") >= lo) & (pl.col("size") < hi))
        jit.append({"size": name, "still_pairs": b.height,
                    "shape_p50": b["shape"].median(), "shape_p90": b["shape"].quantile(0.9),
                    "share_shape_ge_0.25": float((b["shape"] >= 0.25).mean()) if b.height else None})
    JIT = pl.DataFrame(jit)
    JIT.write_csv(run / "shape_jitter_still.csv")

    # 6. boxes per (window, track)
    n = pl.col("n_obs")
    nb = sg.select(pl.when(n <= 2).then(pl.lit("<=2")).when(n <= 4).then(pl.lit("3-4")).when(n <= 9).then(pl.lit("5-9"))
                   .when(n <= 19).then(pl.lit("10-19")).otherwise(pl.lit(">=20")).alias("strong_boxes"))
    NOBS = nb.group_by("strong_boxes").len().with_columns((pl.col("len") / pl.col("len").sum()).alias("share")).sort("strong_boxes")
    NOBS.write_csv(run / "boxes_per_pair.csv")

    allw = windows.height
    write_json_atomic({"git": git_info(), "config_sha256": hashlib.sha256((ROOT / "configs" / "default.yaml").read_bytes()).hexdigest(),
                       "track_gate": tg.model_dump(), "videos": len(vids), "windows": allw, "busy_windows": len(busy),
                       "pairs": sig.height, "pairs_person_vehicle": sg.height}, run / "manifest.json")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, fmt_str_lengths=80, float_precision=3):
        print(f"windows {allw} (busy {len(busy)}, quiet {allw - len(busy)}); (window, track) pairs {sig.height}, "
              f"person/vehicle {sg.height}")
        print("SANITY\n", san)
        print("PREVIEW\n", pv)
        print("TRACKS / ENTRIES\n", IDS)
        print("SHAPE JITTER (still objects, travel < 0.1)\n", JIT)
        print("BOXES PER PAIR\n", NOBS)
    print(f"run: {run}")
    return 0


# ---------------------------------------------------------------- Parts B-C: compare, reproduction check, shortlist


def latest_sweep_run(s: Settings, sweep: Path) -> Path:
    """Latest runs/gate/sweep/<sweep stem>/<split>/* made from this exact sweep file (by sha256)."""
    from anveshan.eval.gate_eval import sweep_runs_folder

    sha = hashlib.sha256(Path(sweep).read_bytes()).hexdigest()
    for run in sorted((s.paths.runs / sweep_runs_folder(sweep, s.eval.track_gate.split)).glob("*"), reverse=True):
        m = run / "manifest.json"
        if m.exists() and json.loads(m.read_text()).get("sweep_sha256") == sha:
            return run
    raise SystemExit(f"no gate_eval run of {sweep}: run gate_eval --sweep {sweep} first")


def evaluate_sweep(s: Settings, sweep: Path, model: str, grid: tuple[float, float], vids: list[str],
                   threshold_model: str) -> dict[str, tuple]:
    """{setting_id: (spec, gate, kept keys)} exactly as gate_eval resolves and applies them."""
    from anveshan.eval.gate_eval import load_tables
    from anveshan.eval.gate_impact import kept_keys
    from anveshan.eval.gate_sweep import (
        USES_TRACK,
        expand_sweep,
        load_sweep,
        resolve,
        resolve_thresholds,
        table_min_conf,
    )

    specs = expand_sweep(load_sweep(sweep)[0], s.gate)
    confs = {table_min_conf(sp, s.gate) for sp in specs}
    tables = load_tables(s, model, grid, vids, confs, with_tracks=any(sp.mode in USES_TRACK for sp in specs))
    base = s.gate.detector.min_conf
    dev = tables[base] if threshold_model == model else load_tables(s, threshold_model, grid, vids, {base})[base]
    th = resolve_thresholds(dev, specs)
    out = {}
    for sp in specs:
        g = resolve(sp, th, s.gate)
        out[sp.setting_id] = (sp, g, kept_keys(tables[table_min_conf(sp, s.gate)], g))
    return out


def reproduction_check(s: Settings) -> pl.DataFrame:
    """Every Stage 1b setting (gate_v1, all grids x detectors) must give the same param_hash and kept-window
    count as the Stage 1b run: proves the new `track` mode changed nothing for the existing modes."""
    from anveshan.config import GateSettings
    from anveshan.eval.gate_eval import grid_label, parse_grid
    from anveshan.eval.gate_sweep import param_hash

    tg, ge = s.eval.track_gate, s.eval.gate_eval
    ref = pl.read_csv(tg.reference_run / "settings.csv")
    # the sweep's `default` setting is the `gate:` block: use the one the reference run had, so the check
    # still holds after `gate:` changes (decision 0010 switched it to the track gate)
    ref_gate = json.loads((tg.reference_run / "manifest.json").read_text())["config"]["gate"]
    s = s.model_copy(update={"gate": GateSettings.model_validate(ref_gate)})
    vids = [e.video_id for e in load_videos(s, "dev")]
    rows = []
    for gtxt in ge.grids:
        grid = parse_grid(gtxt)
        for model in ge.detectors:
            m = model if model.endswith(".pt") else f"{model}.pt"
            res = evaluate_sweep(s, ge.sweep, m, grid, vids, ge.detectors[0] if ge.detectors[0].endswith(".pt")
                                 else f"{ge.detectors[0]}.pt")
            r = {x["setting_id"]: x for x in ref.filter((pl.col("grid") == grid_label(*grid))
                                                         & (pl.col("detector_model") == Path(m).stem)).iter_rows(named=True)}
            for sid, (_, g, keep) in res.items():
                rr = r.get(sid)
                rows.append({"grid": grid_label(*grid), "detector_model": Path(m).stem, "setting_id": sid,
                             "param_hash": param_hash(g), "ref_param_hash": rr and rr["param_hash"],
                             "kept": len(keep), "ref_kept": rr and rr["kept_windows"],
                             "match": bool(rr) and param_hash(g) == rr["param_hash"] and len(keep) == rr["kept_windows"]})
    return pl.DataFrame(rows)


def propose_track_shortlist(rows: pl.DataFrame, targets: list[float]) -> list[dict]:
    """References (none, default, detector presence with heartbeat) + the track setting on the coverage
    Pareto front nearest each skip target (tie: higher coverage) + each pick's heartbeat partner."""
    from anveshan.eval.gate_impact import hb_partner, pareto_front

    reasons: dict[str, list[str]] = {}
    add = lambda sid, why: reasons.setdefault(sid, []).append(why)
    ids = set(rows["setting_id"])
    for sid, why in (("none", "dense reference"), ("default", "the `gate:` block of configs/default.yaml"),
                     ("det_c0.3_f2_pva_hb1", "detector presence + heartbeat (Stage 3c reference)")):
        if sid in ids:
            add(sid, why)
    trk = rows.filter(pl.col("mode") == "track")
    front = pareto_front(trk, "skip_rate", "recall@0.5")
    for t in targets:
        r = (front.with_columns((pl.col("skip_rate") - t).abs().alias("_d"))
             .sort(["_d", "recall@0.5"], descending=[False, True]).row(0, named=True))
        add(r["setting_id"], f"track coverage Pareto front, nearest to {t:.0%} skip")
    for sid in [x for x in list(reasons) if x.startswith("trk_")]:
        p = hb_partner(sid)
        if p in ids and p not in reasons:
            add(p, f"heartbeat {'on' if p.endswith('hb1') else 'off'} partner of {sid}")
    order = {r["setting_id"]: r["skip_rate"] for r in rows.iter_rows(named=True)}
    return sorted(({"setting_id": k, "why": " | ".join(v)} for k, v in reasons.items()), key=lambda d: order[d["setting_id"]])


def cmd_compare(s: Settings, args) -> int:
    from anveshan.eval.caption_metrics import load_events
    from anveshan.eval.gate_impact import (
        busy_windows,
        pareto_front,
        pareto_mask,
        still_keep_rate,
    )
    from anveshan.eval.gate_sweep import param_hash
    from anveshan.eval.track_gate_plots import compare_plot

    tg = s.eval.track_gate
    run = start_run(s.paths.runs, COMPARE_RUNS, "track_gate")
    srun = latest_sweep_run(s, tg.sweep)
    st = pl.read_csv(srun / "settings.csv")
    vids = [e.video_id for e in load_videos(s, tg.split)]
    W, S = _grid(s)
    res = evaluate_sweep(s, tg.sweep, tg.detector, (W, S), vids, tg.detector)
    windows = stage1_windows(s, vids)
    events, _ = load_events(s)
    busy = busy_windows(events, windows, s.eval.caption_metrics.min_overlap_s)
    allw = set(windows.select("video_id", "window_idx").iter_rows())
    quiet = allw - busy

    ref = {r["setting_id"]: r for r in st.iter_rows(named=True)}
    rows, bad = [], []
    for sid, (sp, g, keep) in res.items():
        r = ref[sid]
        if param_hash(g) != r["param_hash"] or len(keep) != r["kept_windows"]:
            bad.append(sid)
        still = still_keep_rate(g, S)
        rows.append({"setting_id": sid, "mode": sp.mode, "heartbeat": g.heartbeat if sp.mode != "none" else None,
                     "travel_min": sp.travel_min, "shape_min": sp.shape_min, "entry_min_track_s": sp.entry_min_track_s,
                     "min_conf": sp.min_conf, "class_set": sp.class_set,
                     "recall@0.5": r["recall@0.5"], "recall_any": r["recall_any"], "lost_rate": r["lost_rate"],
                     "skip_rate": r["skip_rate"], "kept_windows": len(keep),
                     "keep_busy": len(keep & busy) / len(busy), "keep_quiet": len(keep & quiet) / len(quiet),
                     "keep_still_footage": still})
    if bad:
        raise SystemExit(f"keep decisions differ from {srun.name} for {bad}")
    R = pl.DataFrame(rows, infer_schema_length=None)
    R = R.with_columns(
        pl.Series("pareto_skip", R["setting_id"].is_in(pareto_front(R, "skip_rate", "recall@0.5")["setting_id"].implode())),
        pl.Series("pareto_quiet_keep", pareto_mask(R["keep_quiet"].to_list(), R["recall@0.5"].to_list())))
    R.write_csv(run / "track_settings.csv")

    # Stage 1b motion front (8/6, this detector) with its busy/quiet keep rates, for the plot
    st1b = pl.read_csv(tg.reference_run / "settings.csv").filter(
        (pl.col("grid") == tg.grid) & (pl.col("detector_model") == Path(tg.detector).stem))
    mfront = pareto_front(st1b, "skip_rate", "recall@0.5")
    r1b = evaluate_sweep(s, s.eval.gate_eval.sweep, tg.detector, (W, S), vids, tg.detector)
    M = mfront.select("setting_id", "mode", "heartbeat", "recall@0.5", "skip_rate").with_columns(
        pl.Series("keep_quiet", [len(r1b[x][2] & quiet) / len(quiet) for x in mfront["setting_id"]]))
    M.write_csv(run / "stage1b_motion_front.csv")

    REP = reproduction_check(s)
    REP.write_csv(run / "stage1b_reproduction.csv")

    sl = propose_track_shortlist(R, tg.shortlist_skip_targets)
    SL = pl.DataFrame(sl).join(R, on="setting_id", how="left")
    SL.write_csv(run / "shortlist_candidates.csv")
    compare_plot(R, M, SL, run / "tradeoff_track.png")

    write_json_atomic({"git": git_info(), "config_sha256": hashlib.sha256((ROOT / "configs" / "default.yaml").read_bytes()).hexdigest(),
                       "sweep_run": srun.name, "sweep_file": str(Path(tg.sweep).relative_to(ROOT)),
                       "reference_run": tg.reference_run.name, "busy_windows": len(busy), "quiet_windows": len(quiet),
                       "reproduction": {"checked": REP.height, "matching": int(REP["match"].sum())},
                       "shortlist_candidates": sl}, run / "manifest.json")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=120, float_precision=3):
        print(f"reproduction of Stage 1b: {int(REP['match'].sum())}/{REP.height} settings match "
              f"(param_hash and kept windows)")
        if not REP["match"].all():
            print(REP.filter(~pl.col("match")))
        print("STAGE 1b MOTION FRONT with quiet keep rate\n", M)
        print("SHORTLIST CANDIDATES\n", SL.select("setting_id", "skip_rate", "recall@0.5", "recall_any", "keep_busy",
                                                  "keep_quiet", "keep_still_footage", "why"))
    print(f"run: {run}")
    return 0 if REP["match"].all() else 1


# ---------------------------------------------------------------- Part E: why the track gates lose events


WHY_ORDER = ["below thresholds", "tracked too briefly", "detected, never tracked", "nothing detected"]


def dropped_window_reason(tracks: list[dict], untracked_classes: set[str], gate) -> str:
    """Why a track gate skipped one window (its primary rule did not fire), from the most to the least
    'almost': a qualifying track existed but its signals were below the thresholds; tracks of the gate's
    classes existed but with fewer than min_obs strong boxes (and no counted entry/exit); boxes of the
    classes were detected but never got a track ID; no box of the classes at all."""
    t = gate.track
    mine = [x for x in tracks if x["class_name"] in t.classes]
    if any(x["n_obs"] >= t.min_obs for x in mine):
        return "below thresholds"
    if mine:
        return "tracked too briefly"
    if untracked_classes & set(t.classes):
        return "detected, never tracked"
    return "nothing detected"


def section_settings(s: Settings, section: str) -> Settings:
    return s.model_copy(update={"eval": s.eval.model_copy(update={"gate_impact": getattr(s.eval, section)})})


SIGNALS_RUNS = run_folder("gate", "sweep", "track_signals")
COMPARE_RUNS = run_folder("gate", "sweep", "track_compare")


def latest_run_in(s: Settings, folder: str) -> Path:
    """The newest run in runs/<folder>/ (e.g. SIGNALS_RUNS, or gate_impact.impact_runs_folder(...))."""
    run = newest_run(s.paths.runs / folder)
    if run is None:
        raise SystemExit(f"no run under runs/{folder}/")
    return run


def cmd_failures(s: Settings, args) -> int:
    from anveshan.eval.gate_impact import load_shortlist
    from anveshan.eval.judge_select import overlapping_windows

    tg, c = s.eval.track_gate, s.eval.caption_metrics
    mrun = latest_run_in(s, impact_runs_folder("gate_impact_track", "metrics"))
    st = section_settings(s, "gate_impact_track")
    gates, kept, _, st1 = load_shortlist(st)
    by_vid = {v: g.sort("window_idx").to_dicts() for (v,), g in st1.group_by("video_id")}
    confs = {g.track.min_conf for g in gates.values() if g.mode == "track"}
    sig = {cf: all_signals(s, st1.select("video_id", "window_idx", "start", "end"), cf) for cf in confs}
    trk_by = {cf: {} for cf in confs}
    for cf, df in sig.items():
        for r in df.iter_rows(named=True):
            trk_by[cf].setdefault((r["video_id"], r["window_idx"]), []).append(r)
    untracked: dict[tuple[str, int, float], set[str]] = {}
    for v, wins in by_vid.items():
        d = pl.read_parquet(video_dir(s, v, tg.detector) / "detections.parquet").filter(pl.col("track_id").is_null())
        from anveshan.ingest.windows import window_frame_mask

        t = d["t"].to_numpy()
        last = max(w["window_idx"] for w in wins)
        for w in wins:
            m = window_frame_mask(t, w["start"], w["end"], w["window_idx"] == last)
            sub = d.filter(pl.Series(m))
            for cf in confs:
                untracked[(v, w["window_idx"], cf)] = set(sub.filter(pl.col("conf") >= cf)["class_name"].to_list())

    rows = []
    for m in ("gemini", "qwen"):
        lost = pl.read_csv(mrun / f"lost_events_{m}.csv")
        for r in lost.filter(pl.col("gate").str.starts_with("trk_")).iter_rows(named=True):
            g = gates[r["gate"]]
            rows.append({**r, "model": m, "_gate": g})
    # event start/end are not in the lost CSV: join them from the events table
    from anveshan.eval.caption_metrics import load_events

    events, _ = load_events(s)
    span = {e["event_id"]: (e["start"], e["end"]) for e in events.iter_rows(named=True)}
    out = []
    for r in rows:
        g = r.pop("_gate")
        a, b = span[r["event_id"]]
        ev_w = overlapping_windows(by_vid[r["video_id"]], a, b, c.min_overlap_s)
        dropped = [w for w in ev_w if (r["video_id"], w["window_idx"]) not in kept[r["gate"]]]
        cf = g.track.min_conf
        reasons = [dropped_window_reason(trk_by[cf].get((r["video_id"], w["window_idx"]), []),
                                         untracked[(r["video_id"], w["window_idx"], cf)], g) for w in dropped]
        why = min(reasons, key=WHY_ORDER.index) if reasons else "no window dropped"
        out.append({"gate": r["gate"], "model": r["model"], "event_id": r["event_id"], "category": r["category"],
                    "label": r["label"], "duration": r["duration"], "outcome": r["reason"],
                    "kept_overlapping": r["kept_overlapping"], "overlapping": r["overlapping"],
                    "why_dropped": why, "dropped_window_reasons": ";".join(reasons), "sentence": r["sentence"],
                    "judge_reason": r["gated_reason"]})
    F = pl.DataFrame(out)
    F.write_csv(mrun / "track_failures.csv")
    summ = (F.group_by("gate", "model", "why_dropped").len()
            .pivot(on="why_dropped", index=["gate", "model"], values="len").fill_null(0))
    summ = summ.select("gate", "model", *[w for w in WHY_ORDER + ["no window dropped"] if w in summ.columns])
    summ.write_csv(mrun / "track_failures_summary.csv")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, fmt_str_lengths=90):
        print(summ.sort("gate", "model"))
        print(F.group_by("why_dropped", "outcome").len().sort("why_dropped", "outcome"))
        print(F.filter(pl.col("label") == "anomaly").select("gate", "model", "event_id", "outcome", "why_dropped", "sentence"))
    print(f"wrote {mrun / 'track_failures.csv'}")
    return 0


# ---------------------------------------------------------------- report


def cmd_report(s: Settings, args) -> int:
    import math
    import shutil


    _p = lambda x, d=0: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"
    _f = lambda x, d=3: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"
    _ci = lambda r: f"{r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]"

    tg = s.eval.track_gate
    mrun = latest_run_in(s, impact_runs_folder("gate_impact_track", "metrics"))
    crun = latest_run_in(s, COMPARE_RUNS)
    srun = latest_run_in(s, SIGNALS_RUNS)
    m3c = latest_run_in(s, impact_runs_folder("gate_impact", "metrics"))
    for src, name in ((crun / "tradeoff_track.png", "tradeoff_track.png"), (srun / "distributions.png", "signal_distributions.png")):
        shutil.copy(src, mrun / name)
    H = pl.read_csv(mrun / "headline.csv")
    OC = pl.read_csv(mrun / "outcome_counts.csv")
    COV = pl.read_csv(mrun / "coverage_vs_caption_recall.csv")
    B = pl.read_csv(mrun / "bootstrap.csv")
    SENS = pl.read_csv(mrun / "cost_sensitivity.csv").filter(pl.col("price") == "steady")
    J = json.loads((mrun / "metrics.json").read_text())
    F = pl.read_csv(mrun / "track_failures.csv")
    FS = pl.read_csv(mrun / "track_failures_summary.csv")
    TS = pl.read_csv(crun / "track_settings.csv")
    REP = pl.read_csv(crun / "stage1b_reproduction.csv")
    SAN = pl.read_csv(srun / "sanity.csv")
    H3 = pl.read_csv(m3c / "headline.csv")
    lost = {m: pl.read_csv(mrun / f"lost_events_{m}.csv") for m in ("gemini", "qwen")}
    lost3 = {m: pl.read_csv(m3c / f"lost_events_{m}.csv") for m in ("gemini", "qwen")}
    gids = H["gate"].to_list()
    trk = [g for g in gids if g.startswith("trk_")]
    hrow = {r["gate"]: r for r in H.iter_rows(named=True)}
    ts = {r["setting_id"]: r for r in TS.iter_rows(named=True)}
    o = {(r["gate"], r["model"]): r for r in OC.iter_rows(named=True)}
    bd = {(r["gate"], r["comparison"], r["metric"], r["model"]): r for r in B.iter_rows(named=True)}
    sens = lambda gid, scen, share: SENS.filter((pl.col("gate") == gid) & (pl.col("scenario") == scen)
                                                & ((pl.col("activity_share") - share).abs() < 1e-9))["gemini_usd_per_camera_day"]
    dense_usd = hrow["none"]["gemini_usd_per_camera_day_steady"]
    an_lost = lambda L, gid: L.filter((pl.col("gate") == gid) & (pl.col("label") == "anomaly")).height
    L: list[str] = []
    w = L.append

    w("# Stage 1c — Track-activity gate (detector + tracker + heartbeat, no pixel motion)\n")
    w(f"Dev split, 32 videos, 239 UCA events, {tg.grid} grid, `{Path(tg.detector).stem}`. Signals and thresholds are "
      f"object-relative (body sizes) or seconds; none is a dataset quantile. Runs: signals `{srun.name}`, sweep "
      f"`{json.loads((crun / 'manifest.json').read_text())['sweep_run']}`, compare `{crun.name}`, caption metrics "
      f"`{mrun.name}` (judge `{s.judge.selected}`, prompt v{s.judge.prompt_version}). Stage 3c motion results for "
      f"comparison: `{m3c.name}`.\n")

    # ---- headline
    w("## Headline, one sentence per track gate\n")
    w(f"Dense reference: Gemini caption recall {_f(hrow['none']['gemini_caption_recall'])}, Qwen "
      f"{_f(hrow['none']['qwen_caption_recall'])}, Gemini ${dense_usd:.2f} per camera-day on dev (steady price). "
      f"\"10%-busy camera\": the cost projection from Stage 3c's sensitivity model for a camera whose windows are 10% "
      f"busy, from truly still quiet footage (scenario B) to quiet footage like dev's (scenario A).\n")
    for gid in trk:
        r = hrow[gid]
        a, b = sens(gid, "still", 0.10), sens(gid, "uca_quiet", 0.10)
        w(f"- **`{gid}`** skips {_p(r['skip_rate'])} of windows, keeps {_p(r['gemini_share_of_dense'])} of Gemini's dense "
          f"caption recall ({_p(r['qwen_share_of_dense'])} for Qwen), and costs ${r['gemini_usd_per_camera_day_steady']:.2f} "
          f"per camera-day on dev, ${a[0]:.2f}–${b[0]:.2f} on a 10%-busy camera.")
    w("")
    w("How to read a gate ID: `trk_t{travel}_s{shape}_e{entry/exit: min track length in s}_o10_c0.3_pva_hb{heartbeat}`; "
      "`off` = that signal is not used. travel and shape are in body sizes; o10 = a track needs 10 boxes (2 s) in the "
      "window; c0.3 = boxes at confidence ≥ 0.3; pva = people, vehicles and animals.\n")

    # ---- per-gate table
    w("## Per-gate table\n")
    w("Caption recall over 239 events (gated-out events count as not described). Quiet kept = share of dev's quiet "
      "windows (no UCA event) the gate keeps: where cost goes on a real camera. Still = share of windows kept on truly "
      "still footage (heartbeat only).\n")
    w("| Gate | Skip | Coverage@0.5 | Gemini recall (share) | Qwen recall (share) | Gemini / Qwen anomaly-event recall | "
      "Anomaly-labelled events lost (G / Q) | Quiet kept | Still kept | Gemini $/day (dev) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for gid in gids:
        r, t = hrow[gid], ts.get(gid, {})
        still = t.get("keep_still_footage")
        w(f"| `{gid}` | {_p(r['skip_rate'], 1)} | {_f(r['coverage_recall@0.5'])} | {_f(r['gemini_caption_recall'])} "
          f"({_p(r['gemini_share_of_dense'])}) | {_f(r['qwen_caption_recall'])} ({_p(r['qwen_share_of_dense'])}) | "
          f"{_f(r['gemini_anomaly_event_recall'])} / {_f(r['qwen_anomaly_event_recall'])} | "
          f"{an_lost(lost['gemini'], gid)} / {an_lost(lost['qwen'], gid)} | {_p(t.get('keep_quiet'))} | "
          f"{'n/a' if still is None else _p(still)} | ${r['gemini_usd_per_camera_day_steady']:.2f} |")
    w("")
    w("![caption recall vs cost](tradeoff_caption_recall.png)\n")

    # ---- track vs motion at matched skip
    w("## Track gate vs motion gate at the same skip rate\n")
    w("Each track gate next to the Stage 3c motion gate with the closest skip rate (same captions, same judge, same "
      "dense reference).\n")
    w("| Track gate | Skip | Gemini share | Qwen share | Anomaly-labelled lost (G / Q) | Quiet kept || Motion gate | Skip | "
      "Gemini share | Qwen share | Anomaly-labelled lost (G / Q) |")
    w("|---|---|---|---|---|---||---|---|---|---|---|")
    mot = H3.filter(~pl.col("gate").is_in(["none"]) & ~pl.col("gate").str.starts_with("det_"))
    for gid in trk:
        r = hrow[gid]
        mm = mot.with_columns((pl.col("skip_rate") - r["skip_rate"]).abs().alias("_d")).sort("_d").row(0, named=True)
        w(f"| `{gid}` | {_p(r['skip_rate'])} | {_p(r['gemini_share_of_dense'])} | {_p(r['qwen_share_of_dense'])} | "
          f"{an_lost(lost['gemini'], gid)} / {an_lost(lost['qwen'], gid)} | {_p(ts[gid]['keep_quiet'])} || `{mm['gate']}` | "
          f"{_p(mm['skip_rate'])} | {_p(mm['gemini_share_of_dense'])} | {_p(mm['qwen_share_of_dense'])} | "
          f"{an_lost(lost3['gemini'], mm['gate'])} / {an_lost(lost3['qwen'], mm['gate'])} |")
    w("")
    w("**Up to about 50% skip, overall caption recall matches the motion gates at the same skip rate** (within 1–3 "
      "points, inside judge noise); at 61% the track gate is 5 points below the motion gate at 59%. **The track "
      "gates lose anomaly-labelled events that the motion gates keep**: Stage 3c's motion gates lost none up to 50% "
      "skip; the track gates lose 1–2 (Gemini) at 25–35% skip, 4–7 at 48–49% and 9 at 61%. "
      "The in-place losses (pointing and firing a gun, hitting, pushing shelves over) come from the strict thresholds "
      "(travel 1.0 or shape 0.5); the lenient gates (travel 0.25, shape 0.3) keep them all and lose only events the "
      "tracker missed (see *Correction: in-place events and the lenient gates*). On the other side, "
      "the track gates keep fewer quiet windows at the same coverage (e.g. 34% vs 44% for `default` at coverage 0.874), "
      "which is the cost advantage.\n")

    # ---- cost
    w("## Cost on a quiet camera\n")
    w("Gemini $ per camera-day (steady price) projected for cameras with 5–50% busy windows, with the Stage 3c model: "
      "**A** = quiet footage like dev's quiet windows (people and cars in the background, so gates keep many), **B** = "
      "truly still quiet footage (only heartbeat windows kept). A real camera lies between A and B.\n")
    shares = [0.05, 0.10, 0.25, 0.50]
    w("| Gate | " + " | ".join(f"{_p(x)} busy (B – A)" for x in shares) + " |")
    w("|---|" + "---|" * len(shares))
    for gid in gids:
        cells = []
        for x in shares:
            a, b = sens(gid, "still", x), sens(gid, "uca_quiet", x)
            cells.append(f"${b[0]:.2f}" if a.is_empty() else f"${a[0]:.2f} – ${b[0]:.2f}")
        w(f"| `{gid}` | " + " | ".join(cells) + " |")
    hb = J["heartbeat_floor"]
    w(f"\nDetector presence (`det_c0.3_f2_pva_hb1`) has no scenario B: a parked car keeps every window. The heartbeat "
      f"floor is ${hb['gemini_usd_per_camera_day']['steady']:.2f} per camera-day; the heartbeat-off track gates cost "
      f"$2.4–3.9 on a 10%-busy still camera (scenario B).\n")

    # ---- Part A
    w("## Signals (Part A)\n")
    w("| Case | travel | shape | strong boxes |")
    w("|---|---|---|---|")
    for r in SAN.iter_rows(named=True):
        w(f"| {r['label']} ({r['video_id'].replace('_x264', '')} track {r['track_id']}, {r['interval']} s) | "
          f"{_f(r['travel'], 2)} | {_f(r['shape'], 2)} | {r['strong_boxes']} |")
    w("\nJitter of still objects is about 0.02–0.07 travel and ≤ 0.2 shape at every box size; walking and driving are "
      "above 1. In-place actions sit at 0.2–0.45 travel. Vehicles separate cleanly between busy and quiet windows "
      "(parked cars); people do not, because UCA's quiet windows still contain people walking that no sentence "
      "describes.\n")
    w("![signal distributions](signal_distributions.png)\n")

    # ---- Part B
    w("## Sweep and the existing gates (Part B)\n")
    w(f"62 settings ({TS.filter(pl.col('mode') == 'track').height} track + references), sweep "
      f"`{Path(tg.sweep).name}`. **Existing gates unchanged:** all {REP.height} Stage 1b settings (58 × 2 grids × "
      f"2 detectors) reproduce their parameter hash and kept-window count ({int(REP['match'].sum())}/{REP.height}). "
      f"On coverage vs skip the track gates sit on Stage 1b's motion front; at equal coverage they keep fewer quiet "
      f"windows.\n")
    w("![track sweep](tradeoff_track.png)\n")

    # ---- Part E
    w("## Why the track gates lose events (Part E)\n")
    w("For each event described dense but not under a track gate, the dropped overlapping windows are classified "
      "(most specific reason over the dropped windows): **below thresholds** = a tracked object with ≥ 10 boxes was "
      "there but too still; **tracked too briefly** = tracked, but fewer than 10 strong boxes and no counted "
      "entry/exit; **detected, never tracked** = boxes of the classes without a track ID; **nothing detected**.\n")
    w("| Gate | Model | " + " | ".join(c for c in FS.columns if c not in ("gate", "model")) + " |")
    w("|---|---|" + "---|" * (len(FS.columns) - 2))
    for r in FS.sort("gate", "model").iter_rows(named=True):
        w(f"| `{r['gate']}` | {r['model']} | " + " | ".join(str(r[c]) for c in FS.columns if c not in ("gate", "model")) + " |")
    tot = F.group_by("why_dropped").len().sort("len", descending=True)
    w("\nOver all track gates and both models: " + ", ".join(f"{r['why_dropped']} {r['len']}" for r in tot.iter_rows(named=True))
      + ". **Below thresholds dominates**: the object was tracked, the gate saw it, and judged it inactive.\n")
    w("Anomaly-labelled losses (each event once, gates where it is lost):\n")
    an = F.filter(pl.col("label") == "anomaly")
    for (eid,), g in an.group_by("event_id", maintain_order=True):
        r0 = g.row(0, named=True)
        w(f"- **{eid}** ({r0['category']}, {r0['duration']:.1f} s): \"{r0['sentence']}\" — "
          f"{', '.join(sorted(set(g['why_dropped'])))}; lost by {g['gate'].n_unique()} track gate(s) "
          f"({', '.join(sorted(set(g['model'])))}).")
    w("")

    # ---- correction: in-place events vs the lenient gates
    from anveshan.eval.judge_select import overlapping_windows

    w("## Correction: in-place events and the lenient gates\n")
    w("An earlier draft of this report said the track gates are blind to in-place violence. That holds only for the "
      "strict thresholds. The table gives, for each anomaly-labelled event lost *below thresholds* by some gate, the "
      f"largest travel and shape of any person track (≥ {tg.min_obs} boxes at confidence ≥ {tg.min_conf}) in the "
      "windows overlapping the event, and the gates that lose it.\n")
    jrun = latest_run_in(s, impact_runs_folder("gate_impact_track", "judge"))
    EV = pl.read_parquet(jrun / "judge_results.parquet").unique("event_id").select("event_id", "video_id", "start", "end")
    SIG = (pl.read_parquet(srun / "signals.parquet").with_columns(class_group(tg.class_groups))
           .filter((pl.col("group") == "person") & (pl.col("n_obs") >= tg.min_obs)))
    below = an.filter(pl.col("why_dropped") == "below thresholds")["event_id"].unique(maintain_order=True).to_list()
    WIN = stage1_windows(s, EV.filter(pl.col("event_id").is_in(below))["video_id"].unique().to_list())
    wins = {v: g.sort("window_idx").to_dicts() for (v,), g in WIN.group_by("video_id")}
    short = lambda g: g.split("_o")[0] + "_" + g.split("_")[-1]
    inplace: list[tuple[float, float]] = []
    inplace_ids: list[tuple[str, float, float]] = []
    w("| Event | Max person travel | Max person shape | Lost by |")
    w("|---|---|---|---|")
    for e in EV.filter(pl.col("event_id").is_in(below)).sort("event_id").iter_rows(named=True):
        idx = [x["window_idx"] for x in overlapping_windows(wins[e["video_id"]], e["start"], e["end"],
                                                            s.eval.caption_metrics.min_overlap_s)]
        sg = SIG.filter((pl.col("video_id") == e["video_id"]) & pl.col("window_idx").is_in(idx))
        if sg.height and sg["travel"].max() < 1.0:
            inplace.append((sg["travel"].max(), sg["shape"].max()))
            inplace_ids.append((e["event_id"], sg["travel"].max(), sg["shape"].max()))
        gl = sorted({short(g) for g in an.filter(pl.col("event_id") == e["event_id"])["gate"]})
        w(f"| {e['event_id']} | {_f(sg['travel'].max(), 2)} | {_f(sg['shape'].max(), 2)} | {', '.join(gl)} |")
    len_ = [g for g in trk if ts[g]["travel_min"] == 0.25 and ts[g]["shape_min"] == 0.3]
    lw = an.filter(pl.col("gate").is_in(len_))
    lw_txt = ", ".join(f"{eid} ({'; '.join(sorted(set(g['why_dropped'])))})"
                       for (eid,), g in lw.group_by("event_id", maintain_order=True))
    crossed = [(t, h) for t, h in inplace if t >= 0.25 or h >= 0.3]
    under = [eid for eid, t, h in inplace_ids if t < 0.25 and h < 0.3]
    w(f"\nThe lenient gates ({', '.join(f'`{g}`' for g in len_)}) keep every one of these. Their anomaly-labelled "
      f"losses are {lw_txt}: tracker failures, not thresholds. Of the {len(inplace)} in-place events (max person "
      f"travel below 1 body size), {len(crossed)} cross travel 0.25 or shape 0.3: a gun drawn or a fight moves the box "
      "a little and changes its shape as arms extend. The other "
      f"{len(under)} ({', '.join(under)}) stay below both and are kept only by the **entry/exit rule**: someone "
      "enters or leaves the scene in the same window, so the entry/exit part of the gate matters. **The margin is "
      f"thin**: the crossing events sit at travel {min(t for t, _ in crossed):.2f}–{max(t for t, _ in crossed):.2f} "
      f"and shape {min(h for _, h in crossed):.2f}–{max(h for _, h in crossed):.2f}, while still objects jitter up to "
      "about 0.2 shape (Part A); this is one dev set.\n")

    # ---- coverage vs caption, gained, bootstrap
    w("## Coverage vs caption recall, gained events, bootstrap\n")
    w("| Gate | Coverage@0.5 | Gemini still described | Qwen still described | Gained (G / Q) | Gemini gated − dense [95% CI] | "
      "Qwen drop − Gemini drop |")
    w("|---|---|---|---|---|---|---|")
    cv = {r["gate"]: r for r in COV.iter_rows(named=True)}
    for gid in gids[1:]:
        c0 = cv[gid]
        w(f"| `{gid}` | {_f(c0['coverage_recall@0.5'])} | {_f(c0['gemini_still_described'])} | "
          f"{_f(c0['qwen_still_described'])} | {o[(gid, 'gemini')]['gained']} / {o[(gid, 'qwen')]['gained']} | "
          f"{_ci(bd[(gid, 'gated_minus_dense', 'caption_recall', 'gemini')])} | "
          f"{_ci(bd[(gid, 'qwen_drop_minus_gemini_drop', 'caption_recall', 'both')])} |")
    w(f"\n{s.eval.caption_metrics.bootstrap_resamples} paired resamples of the 32 dev videos, seed "
      f"{s.eval.caption_metrics.seed} (same as Stage 3c). Gained events (judge answering differently on fewer captions) "
      f"stay at 0–3 per gate, as in Stage 3c.\n")

    # ---- caveats, notes
    w("## Caveats\n")
    w("- **Thresholds were chosen on dev.** They are object-relative, so they should transfer better than pixel "
      "thresholds, but only footage from other cameras can show it.")
    w("- **The track gate's main promised advantage is not measurable here**: robustness to sensor noise, night, rain "
      "and lighting. Dev clips are short daytime incidents.")
    w("- **Tracking at 5 fps with YOLO11m**: small, distant or dark people are missed or tracked briefly; 9% of "
      "stored detections never get a track ID.")
    w("- **Quiet windows contain unannotated people**, so the quiet keep rate overstates cost for people.")
    w("- **Judge** agreement 72.5% (Stage 3a); differences of 1–2 events between gates are within judge noise. "
      "41 anomaly-labelled events, 8 normal videos.\n")
    w("## Notes for later\n")
    w("- **Thin margin for in-place actions.** If long real footage pushes still-object jitter into the 0.25–0.5 "
      "range, options are a person-interaction signal (two people close, from existing tracks), a per-track motion "
      "signal *inside the box*, or pose keypoints; in that order, because only the first needs no pixels or new model.")
    w("- **Long real footage, including night**, to measure the real quiet keep rate of each gate (where the cost is) "
      "and the noise robustness the track gate is meant to bring.")
    w("- **Untracked detections** (9%): a track gate could also count untracked boxes as presence-only evidence.")
    (mrun / "summary.md").write_text("\n".join(L) + "\n")
    print(f"wrote {mrun / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.track_gate", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["signals", "compare", "failures", "report"])
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    s = load_settings(a.config) if a.config else load_settings()
    if s.eval.track_gate is None or s.eval.caption_metrics is None:
        raise SystemExit("config needs eval.track_gate and eval.caption_metrics")
    return {"signals": cmd_signals, "compare": cmd_compare, "failures": cmd_failures, "report": cmd_report}[a.command](s, a)


if __name__ == "__main__":
    sys.exit(main())
