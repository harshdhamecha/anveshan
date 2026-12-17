"""Stage 3c: what each candidate gate does to caption recall and cost (Qwen3-VL-8B and Gemini 3.8 Flash).

    uv run python -m anveshan.eval.gate_impact shortlist   # Part A: propose ~8-12 gates from Stage 1b
    uv run python -m anveshan.eval.gate_impact dryrun      # Part B: new judge calls, cost, 3 changed inputs
    uv run python -m anveshan.eval.gate_impact judge [--yes]   # Part B: judge every gated input (cached ones free)
    uv run python -m anveshan.eval.gate_impact metrics     # Parts B-F: tables, bootstrap, plots
    uv run python -m anveshan.eval.gate_impact report      # summary.md in the latest metrics run

No new captioning. Every 8/6 window was captioned on its own (its own clip, a prompt that depends
only on its own duration), so a gated run would caption exactly the kept windows with the same
inputs: gating = dropping the skipped windows' captions from the dense Stage 2 run.

Gates come from Stage 1b (anveshan.eval.gate_sweep / gate_eval). The approved shortlist lives in
eval.gate_impact.shortlist as setting IDs with resolved parameters; every command checks each entry
against Stage 1b's settings.csv (same parameter hash, same kept-window count) before using it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import re
import sys
from pathlib import Path

import polars as pl
import yaml

from anveshan.caption.cache import tables_dir
from anveshan.config import ROOT, GateImpactGate, GateSettings, Settings, load_settings
from anveshan.eval.anomaly_labels import labels_path
from anveshan.eval.caption_metrics import (
    NORMAL as NORMAL_CATEGORY,
)
from anveshan.eval.caption_metrics import (
    event_item,
    load_captions,
    load_events,
    model_tags,
    run_judge,
    to_judge_item,
)
from anveshan.eval.gate_eval import load_tables
from anveshan.eval.gate_sweep import (
    USES_DETECTOR,
    USES_MOTION,
    USES_TRACK,
    expand_sweep,
    load_sweep,
    param_hash,
    resolve,
    resolve_thresholds,
    table_min_conf,
)
from anveshan.eval.judge import make_judge
from anveshan.eval.judge_select import overlapping_windows
from anveshan.ingest.gate import select_windows
from anveshan.ingest.runlog import (
    git_info,
    grid_tag,
    newest_run,
    run_folder,
    start_run,
    video_dir,
    write_json_atomic,
)
from anveshan.ingest.videos import load_videos

log = logging.getLogger("anveshan.gate_impact")

RUNS = "gate_impact"  # the config section this process runs; main() sets it (gate_impact_track = Stage 1c)
IMPACT_KIND = {"gate_impact": "motion", "gate_impact_track": "track"}  # section -> runs/gate/impact/<kind>/


def impact_runs_folder(section: str, step: str) -> str:
    """runs/gate/impact/<motion|track>/<step>/ for a config section and a step (shortlist, dryrun, judge, metrics)."""
    if section not in IMPACT_KIND:
        raise SystemExit(f"no runs folder for section {section!r}; known: {sorted(IMPACT_KIND)}")
    return run_folder("gate", "impact", IMPACT_KIND[section], step)
COVERAGE = "recall@0.5"  # Stage 1b's main coverage metric (eval.gate_eval.recall_tau = 0.5)
MODE_ORDER = ["motion", "detector", "motion_and_detector"]


# ---------------------------------------------------------------- Part A: pure shortlist rules


def pareto_front(df: pl.DataFrame, x: str = "skip_rate", y: str = COVERAGE) -> pl.DataFrame:
    """Settings no other setting beats on both axes (skips at least as much AND covers at least as
    much, strictly better on one). Example: mot_dfp90_q10_hb0 (11% skip, 0.996) dominates every
    detector-only setting (6-9% skip, <= 0.983), so none of those is on the front."""
    xs, ys = df[x].to_list(), df[y].to_list()
    keep = [not any(xo >= xi and yo >= yi and (xo > xi or yo > yi) for xo, yo in zip(xs, ys))
            for xi, yi in zip(xs, ys)]
    return df.filter(pl.Series(keep)).sort(x)


def hb_partner(setting_id: str) -> str | None:
    """The same setting with the heartbeat flipped (`..._hb0` <-> `..._hb1`); None if the ID has no
    heartbeat suffix (`none`, `default`)."""
    m = re.fullmatch(r"(.*)_hb([01])", setting_id)
    return f"{m.group(1)}_hb{1 - int(m.group(2))}" if m else None


def propose_shortlist(df: pl.DataFrame, skip_targets: list[float]) -> list[dict]:
    """Candidate gates with the reasons each is on the list, ordered by skip rate.

    df: Stage 1b settings.csv rows for one grid and detector. Rules, in order:
    1. `none` (dense reference) and `default` (the config's gate)
    2. Stage 1b's best-at-target settings (non-empty `best_for`)
    3. per skip target, the coverage-Pareto setting nearest that skip rate (tie: higher coverage)
    4. every (mode, heartbeat) pair Stage 1b swept must appear. A missing pair is filled with the
       heartbeat partner of a listed setting of that mode if one exists (a clean on/off
       comparison), else with that pair's own best setting (highest coverage, then highest skip).
    """
    reasons: dict[str, list[str]] = {}

    def add(sid: str, why: str) -> None:
        reasons.setdefault(sid, []).append(why)

    ids = set(df["setting_id"])
    for sid, why in (("none", "dense reference (= Stage 3b)"), ("default", "the `gate:` block of configs/default.yaml")):
        if sid in ids:
            add(sid, why)
    for r in df.filter(pl.col("best_for").fill_null("") != "").iter_rows(named=True):
        add(r["setting_id"], f"Stage 1b best at coverage target(s) {r['best_for'].replace(';', ', ')}")
    front = pareto_front(df)
    for t in skip_targets:
        r = (front.with_columns((pl.col("skip_rate") - t).abs().alias("_d"))
             .sort(["_d", COVERAGE], descending=[False, True]).row(0, named=True))
        add(r["setting_id"], f"coverage Pareto front, nearest to {t:.0%} skip")

    row = {r["setting_id"]: r for r in df.iter_rows(named=True)}
    for mode in MODE_ORDER:
        for hb in (False, True):
            pair = df.filter((pl.col("mode") == mode) & (pl.col("heartbeat") == hb))
            if pair.is_empty() or any(row[s]["mode"] == mode and row[s]["heartbeat"] == hb for s in reasons):
                continue
            partner = next((p for s in reasons if row[s]["mode"] == mode
                            for p in [hb_partner(s)] if p in ids and row[p]["heartbeat"] == hb), None)
            if partner:
                add(partner, f"heartbeat {'on' if hb else 'off'} partner of {hb_partner(partner)} "
                             f"(same parameters: isolates the heartbeat)")
            else:
                best = pair.sort([COVERAGE, "skip_rate"], descending=True).row(0, named=True)
                add(best["setting_id"], f"{mode} with heartbeat {'on' if hb else 'off'} was not on the list: "
                                        f"its best setting (highest coverage, then skip)")
    out = [{"setting_id": s, "reasons": rs} for s, rs in reasons.items()]
    return sorted(out, key=lambda d: (row[d["setting_id"]]["skip_rate"], d["setting_id"]))


# ---------------------------------------------------------------- gates: config <-> Stage 1b


def gate_entry(sid: str, g: GateSettings) -> GateImpactGate:
    """The config entry for a resolved Stage 1b setting (only the parameters its mode uses)."""
    d: dict = {"id": sid, "mode": g.mode}
    if g.mode != "none":
        d["heartbeat"] = g.heartbeat
    if g.mode in USES_MOTION:
        d.update(signal=g.motion.signal, threshold=g.motion.threshold)
    if g.mode in USES_DETECTOR:
        d.update(min_conf=g.detector.min_conf, min_frames=g.detector.min_frames, classes=list(g.detector.classes))
    if g.mode in USES_TRACK:
        tr = g.track
        d.update(classes=list(tr.classes), min_conf=tr.min_conf, min_obs=tr.min_obs, travel_min=tr.travel_min,
                 shape_min=tr.shape_min, shape_min_size_px=tr.shape_min_size_px, entry_min_track_s=tr.entry_min_track_s)
    return GateImpactGate.model_validate(d)


def to_gate(e: GateImpactGate, default_gate: GateSettings) -> GateSettings:
    """GateSettings for a config entry, built the way gate_sweep.resolve builds Stage 1b's: start
    from the default gate (heartbeat_s etc.) and override what the entry's mode uses."""
    g = default_gate.model_dump()
    g["mode"], g["heartbeat"] = e.mode, e.heartbeat
    if e.mode in USES_MOTION:
        g["motion"].update(signal=e.signal, threshold=e.threshold)
    if e.mode in USES_DETECTOR:
        g["detector"].update(classes=list(e.classes), min_frames=e.min_frames, min_conf=e.min_conf)
    elif e.mode in USES_TRACK:  # the windows table is built at the track's min_conf (= gate_sweep.table_min_conf)
        g["track"] = {"classes": list(e.classes), "min_conf": e.min_conf, "min_obs": e.min_obs,
                      "travel_min": e.travel_min, "shape_min": e.shape_min,
                      "shape_min_size_px": e.shape_min_size_px, "entry_min_track_s": e.entry_min_track_s}
        g["detector"]["min_conf"] = e.min_conf
    else:
        g["detector"]["min_conf"] = default_gate.detector.min_conf  # = gate_sweep.table_min_conf
    return GateSettings.model_validate(g)


def stage1b_settings(s: Settings) -> pl.DataFrame:
    """Stage 1b settings.csv rows for the captions' grid and detector (8/6, yolo11m)."""
    gi, c = s.eval.gate_impact, s.eval.caption_metrics
    det = Path(s.captioning.windows_from).stem
    df = pl.read_csv(gi.gate_eval_run / "settings.csv", schema_overrides={"best_for": pl.String})
    df = df.filter((pl.col("grid") == c.grid) & (pl.col("detector_model") == det))
    if df.is_empty():
        raise SystemExit(f"{gi.gate_eval_run}/settings.csv has no rows for grid {c.grid}, detector {det}")
    return df


def dev_tables(s: Settings, confs: set[float], with_tracks: bool = False) -> dict[float, pl.DataFrame]:
    """All dev 8/6 windows of the captions' detector, one table per detector min_conf (Stage 1b's loader)."""
    c = s.eval.caption_metrics
    W, S = (float(x) for x in c.grid.split("/"))
    vids = [e.video_id for e in load_videos(s, c.split)]
    return load_tables(s, s.captioning.windows_from, (W, S), vids, confs, with_tracks=with_tracks)


def check_entries(entries: list[GateImpactGate], s: Settings, stage1b: pl.DataFrame,
                  tables: dict[float, pl.DataFrame]) -> list[dict]:
    """Each entry must be the Stage 1b setting of the same ID: same parameter hash and same number of
    kept windows. Raises SystemExit on any mismatch; returns one row per entry."""
    by_id = {r["setting_id"]: r for r in stage1b.iter_rows(named=True)}
    rows, bad = [], []
    for e in entries:
        g = to_gate(e, s.gate)
        ref = by_id.get(e.id)
        kept = int(select_windows(tables[g.detector.min_conf], g)["keep"].sum())
        ok = ref is not None and param_hash(g) == ref["param_hash"] and kept == ref["kept_windows"]
        rows.append({"id": e.id, "param_hash": param_hash(g), "kept_windows": kept, "matches_stage1b": ok})
        if not ok:
            bad.append(f"{e.id}: hash {param_hash(g)} vs {ref and ref['param_hash']}, kept {kept} vs "
                       f"{ref and ref['kept_windows']}")
    if bad:
        raise SystemExit("gate entries don't match Stage 1b settings.csv:\n  " + "\n  ".join(bad))
    return rows


def params_text(e: GateImpactGate) -> str:
    p = []
    if e.mode in USES_MOTION:
        p.append(f"{e.signal} > {e.threshold:.6g}")
    if e.mode in USES_DETECTOR:
        p.append(f"{'/'.join(e.classes)} in >= {e.min_frames} frames at conf >= {e.min_conf:g}")
    if e.mode in USES_TRACK:
        sig = [f"travel >= {e.travel_min:g}" if e.travel_min is not None else None,
               f"shape >= {e.shape_min:g}" if e.shape_min is not None else None,
               f"entry/exit of tracks >= {e.entry_min_track_s:g} s" if e.entry_min_track_s is not None else None]
        p.append(f"{'/'.join(e.classes)} at conf >= {e.min_conf:g}, >= {e.min_obs} boxes: "
                 + " or ".join(x for x in sig if x))
    if e.mode != "none":
        p.append(f"heartbeat {'on' if e.heartbeat else 'off'}")
    return "; ".join(p) or "keep every window"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- Part B: gated judge items


def kept_keys(windows: pl.DataFrame, gate: GateSettings) -> set[tuple[str, int]]:
    """(video_id, window_idx) of the windows `select_windows` keeps: the gated run's input."""
    return set(select_windows(windows, gate).filter("keep").select("video_id", "window_idx").iter_rows())


def load_shortlist(s: Settings) -> tuple[dict[str, GateSettings], dict[str, set[tuple[str, int]]], list[dict],
                                         pl.DataFrame]:
    """Approved gates (config order), the windows each keeps, the Stage 1b checks, and the Stage 1
    windows table at the default min_conf (for is_heartbeat)."""
    entries = s.eval.gate_impact.shortlist
    if not entries:
        raise SystemExit("eval.gate_impact.shortlist is empty: run `shortlist` and approve a list first")
    gates = {e.id: to_gate(e, s.gate) for e in entries}
    tables = dev_tables(s, {g.detector.min_conf for g in gates.values()} | {s.gate.detector.min_conf},
                        with_tracks=any(g.mode in USES_TRACK for g in gates.values()))
    checks = check_entries(entries, s, stage1b_settings(s), tables)
    kept = {gid: kept_keys(tables[g.detector.min_conf], g) for gid, g in gates.items()}
    return gates, kept, checks, tables[s.gate.detector.min_conf]


def gated_item(ev: dict, windows: list[dict], kept_idx: set[int], min_overlap_s: float, model: str,
               gate_id: str) -> dict:
    """The judge item for one (event, model, gate): 3b's item built from the KEPT windows only.

    Filtering the window list before the overlap rule keeps the order, so an event whose overlapping
    windows are all kept renders byte-identically to 3b (same judge cache key). Status:
    - `no_window`: no window overlaps the event even dense (grid ceiling; excluded, as in 3b)
    - `gated_out`: windows overlap dense, but the gate keeps none -> not described (stays in the denominator)
    - `no_captions` / `judge`: as in 3b, on the kept windows
    """
    dense = overlapping_windows(windows, ev["start"], ev["end"], min_overlap_s)
    it = event_item(ev, [w for w in windows if w["window_idx"] in kept_idx], min_overlap_s, model)
    if it["status"] == "no_window" and dense:
        it["status"] = "gated_out"
    return {**it, "item_id": f"{ev['event_id']}|{model}|{gate_id}", "gate": gate_id,
            "n_windows_dense": len(dense), "sentence": ev["sentence"], "start": ev["start"], "end": ev["end"]}


def build_gated_items(events: pl.DataFrame, caps: dict, kept: dict[str, set[tuple[str, int]]],
                      min_overlap_s: float) -> list[dict]:
    """Every gate x event x model, gates in config order."""
    out = []
    for gid, keys in kept.items():
        by_vid: dict[str, set[int]] = {}
        for v, i in keys:
            by_vid.setdefault(v, set()).add(i)
        for ev in events.iter_rows(named=True):
            for m in sorted(caps):
                out.append(gated_item(ev, caps[m].get(ev["video_id"], []), by_vid.get(ev["video_id"], set()),
                                      min_overlap_s, m, gid))
    return out


def check_caption_windows(caps: dict, kept: dict[str, set[tuple[str, int]]]) -> None:
    """Every kept window has a dense caption record, and `none` keeps exactly the captioned windows."""
    for m, by_vid in caps.items():
        have = {(v, w["window_idx"]) for v, ws in by_vid.items() for w in ws}
        for gid, keys in kept.items():
            if not keys <= have:
                raise SystemExit(f"gate {gid} keeps {len(keys - have)} windows with no {m} caption")
        if "none" in kept and kept["none"] != have:
            raise SystemExit(f"`none` keeps {len(kept['none'])} windows but {m} has {len(have)} captioned")


def judge_keys(s: Settings, items: list[dict]) -> tuple[dict[str, str], set[str]]:
    """{item_id: judge cache key} for `judge` items, and the keys already in the judge cache.
    The key hashes what the judge sees (not the item id), so identical inputs share one call."""
    judge = make_judge(s)
    keys = {it["item_id"]: judge.key(to_judge_item(it), "") for it in items if it["status"] == "judge"}
    cached = {k for k in set(keys.values()) if judge.cache.get(judge.judge_id, k) is not None}
    return keys, cached


def outcome_counts(items: list[dict]) -> pl.DataFrame:
    df = pl.DataFrame([{k: it[k] for k in ("gate", "model", "status")} for it in items])
    order = {g: i for i, g in enumerate(dict.fromkeys(it["gate"] for it in items))}
    return (df.group_by("gate", "model", "status").len().pivot(on="status", index=["gate", "model"], values="len")
            .fill_null(0).with_columns(pl.col("gate").replace_strict(order).alias("_o")).sort("_o", "model").drop("_o"))


def pick_examples(cands: list[dict], n: int, seed: int) -> list[dict]:
    """n seeded examples, spread over models first, then over gates."""
    rng = random.Random(seed)
    pool = sorted(cands, key=lambda it: it["item_id"])
    rng.shuffle(pool)
    out: list[dict] = []
    for want_new_model in (True, False):
        for it in pool:
            if len(out) == n:
                return out
            if it in out or it["gate"] in {o["gate"] for o in out}:
                continue
            if want_new_model and it["model"] in {o["model"] for o in out}:
                continue
            out.append(it)
    return out


# ---------------------------------------------------------------- commands


def cmd_shortlist(s: Settings, args) -> int:
    gi, c = s.eval.gate_impact, s.eval.caption_metrics
    run = start_run(s.paths.runs, impact_runs_folder(RUNS, "shortlist"), RUNS)
    st1b = stage1b_settings(s)
    proposal = propose_shortlist(st1b, gi.skip_targets)

    # Resolve each candidate exactly as Stage 1b did: same sweep file, thresholds from all dev windows.
    man1b = json.loads((gi.gate_eval_run / "manifest.json").read_text())
    sweep, sweep_sha = load_sweep(s.eval.gate_eval.sweep)
    if sweep_sha != man1b["sweep_sha256"]:
        raise SystemExit(f"{s.eval.gate_eval.sweep} changed since Stage 1b run {gi.gate_eval_run.name}")
    specs = {sp.setting_id: sp for sp in expand_sweep(sweep, s.gate)}
    tables = dev_tables(s, {table_min_conf(sp, s.gate) for sp in specs.values()})
    thresholds = resolve_thresholds(tables[s.gate.detector.min_conf], list(specs.values()))
    entries = [gate_entry(p["setting_id"], resolve(specs[p["setting_id"]], thresholds, s.gate)) for p in proposal]
    checks = check_entries(entries, s, st1b, tables)  # round trip: config entry -> same keep decisions

    ref = {r["setting_id"]: r for r in st1b.iter_rows(named=True)}
    table = pl.DataFrame([{
        "setting_id": e.id, "mode": e.mode, "parameters": params_text(e),
        "skip_rate": ref[e.id]["skip_rate"], "kept_windows": ref[e.id]["kept_windows"],
        "coverage_recall@0.5": ref[e.id][COVERAGE], "why": " | ".join(p["reasons"]),
    } for e, p in zip(entries, proposal)])
    table.write_csv(run / "shortlist_candidates.csv")
    front = pareto_front(st1b).select("setting_id", "mode", "heartbeat", "skip_rate", COVERAGE)
    front.write_csv(run / "coverage_pareto_front.csv")
    proposed = [e.model_dump(exclude_none=True) for e in entries]
    (run / "shortlist_proposed.yaml").write_text(
        "# Paste under eval.gate_impact.shortlist after approval (thresholds are exact, not rounded).\n"
        + yaml.safe_dump({"shortlist": proposed}, sort_keys=False, default_flow_style=None, width=200))
    write_json_atomic({"git": git_info(), "grid": c.grid, "detector": Path(s.captioning.windows_from).stem,
                       "skip_targets": gi.skip_targets, "stage1b_run": gi.gate_eval_run.name,
                       "stage1b_settings_sha256": sha256(gi.gate_eval_run / "settings.csv"),
                       "sweep_file": str(Path(s.eval.gate_eval.sweep).relative_to(ROOT)), "sweep_sha256": sweep_sha,
                       "config_sha256": sha256(ROOT / "configs" / "default.yaml"),
                       "candidates": proposed, "checks": checks}, run / "manifest.json")

    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, fmt_str_lengths=200):
        print(f"coverage Pareto front ({front.height} of {st1b.height} settings):\n{front}\n")
        print(f"proposed shortlist ({table.height}):\n{table}")
    print(f"\nall {len(checks)} candidates match Stage 1b (parameter hash and kept windows)\nrun: {run}")
    return 0


def prepare(s: Settings) -> dict:
    """Shortlist, events, captions and every gated item, after checking that `none` reproduces 3b
    exactly (same statuses, every judged input already in the judge cache)."""
    gi, c = s.eval.gate_impact, s.eval.caption_metrics
    gates, kept, checks, st1 = load_shortlist(s)
    events, uca_checks = load_events(s)
    caps = load_captions(s)
    check_caption_windows(caps, kept)
    items = build_gated_items(events, caps, kept, c.min_overlap_s)
    dense_res = pl.read_parquet(gi.caption_judge_run / "judge_results.parquet")
    dense_status = {(r["event_id"], r["model"]): r["status"] for r in dense_res.iter_rows(named=True)}
    none_items = [it for it in items if it["gate"] == "none"]
    mism = sum(dense_status[(it["event_id"], it["model"])] != it["status"] for it in none_items)
    keys, cached = judge_keys(s, items)
    none_uncached = sum(keys[it["item_id"]] not in cached for it in none_items if it["status"] == "judge")
    if mism or none_uncached:
        raise SystemExit(f"`none` does not reproduce 3b: {mism} status mismatches, {none_uncached} judge inputs not cached")
    return {"gates": gates, "kept": kept, "checks": checks, "stage1_windows": st1, "events": events, "uca_checks": uca_checks,
            "caps": caps, "items": items, "dense_res": dense_res, "keys": keys, "cached": cached,
            "none_items": none_items}


def cmd_dryrun(s: Settings, args) -> int:
    gi, c = s.eval.gate_impact, s.eval.caption_metrics
    run = start_run(s.paths.runs, impact_runs_folder(RUNS, "dryrun"), RUNS)
    P = prepare(s)
    gates, checks, events, caps, items = P["gates"], P["checks"], P["events"], P["caps"], P["items"]
    dense_res, keys, cached, none_items = P["dense_res"], P["keys"], P["cached"], P["none_items"]

    # New judge calls: distinct inputs not in the cache. Only partly-gated events can need one.
    judged = [it for it in items if it["status"] == "judge"]
    partial = [it for it in judged if it["n_windows"] < it["n_windows_dense"]]
    new_keys = {keys[it["item_id"]] for it in judged} - cached
    per_gate = []
    for gid in gates:
        g_items = [it for it in judged if it["gate"] == gid]
        g_new = {keys[it["item_id"]] for it in g_items} - cached
        per_gate.append({"gate": gid, "judge_items": len(g_items),
                         "partly_gated": sum(it["n_windows"] < it["n_windows_dense"] for it in g_items),
                         "new_inputs": len(g_new)})
    est = {"items": len(items), "judge_items": len(judged), "distinct_judge_inputs": len({keys[it["item_id"]] for it in judged}),
           "fully_kept_judge_items_cached": sum(keys[it["item_id"]] in cached for it in judged if it["n_windows"] == it["n_windows_dense"]),
           "fully_kept_judge_items": sum(it["n_windows"] == it["n_windows_dense"] for it in judged),
           "partly_gated_judge_items": len(partial), "new_judge_calls": len(new_keys),
           "per_call_usd": c.judge_per_call_usd, "estimated_cost_usd": round(len(new_keys) * c.judge_per_call_usd, 2),
           "mean_caption_events_new_inputs": round(sum(it["n_caption_events"] for it in partial if keys[it["item_id"]] in new_keys)
                                                   / max(sum(keys[it["item_id"]] in new_keys for it in partial), 1), 2),
           "mean_caption_events_3b": round(dense_res.filter(pl.col("status") == "judge")["n_caption_events"].mean(), 2)}
    counts = outcome_counts(items)

    # Examples: partly gated (some, not all, overlapping windows removed) and not yet judged. Judge them now.
    cands = [it for it in partial if keys[it["item_id"]] in new_keys]
    ex = pick_examples(cands, gi.dryrun_examples, c.seed)
    rows, summ = run_judge(s, ex)
    judge = make_judge(s)
    dense_by = {(r["event_id"], r["model"]): r for r in dense_res.iter_rows(named=True)}
    ev_by = {e["event_id"]: e for e in events.iter_rows(named=True)}
    shown = []
    for it, r in zip(ex, rows):
        ev = ev_by[it["event_id"]]
        dense_it = {**event_item(ev, caps[it["model"]][ev["video_id"]], c.min_overlap_s, it["model"]),
                    "sentence": ev["sentence"], "start": ev["start"], "end": ev["end"]}
        d = dense_by[(it["event_id"], it["model"])]
        ans = lambda x: {k: x[k] for k in ("described", "matched_event", "actor_ok", "action_ok", "object_ok", "reason")}
        shown.append({"item": it["item_id"], "kept_windows": f"{it['n_windows']}/{it['n_windows_dense']}",
                      "kept_window_idx": it["window_idx"], "dense_window_idx": dense_it["window_idx"],
                      "dense_input": judge.prompt.render_user(to_judge_item(dense_it)), "dense_output": ans(d),
                      "gated_input": judge.prompt.render_user(to_judge_item(it)), "gated_output": ans(r)})
    write_json_atomic(shown, run / "dryrun_examples.json")
    pl.DataFrame([{k: v for k, v in it.items() if k not in ("captions", "sentence", "window_idx")} for it in items]
                 ).write_csv(run / "dryrun_items.csv")
    counts.write_csv(run / "outcome_counts.csv")
    pl.DataFrame(per_gate).write_csv(run / "new_calls_per_gate.csv")
    write_json_atomic({"git": git_info(), "config_sha256": sha256(ROOT / "configs" / "default.yaml"),
                       "judge": {"model": s.judge.selected, "prompt_version": s.judge.prompt_version},
                       "dense_judge_run": gi.caption_judge_run.name, "shortlist": checks,
                       "none_reproduces_3b": True, "estimate": est, "examples_judge_run": summ},
                      run / "manifest.json")

    for e in shown:
        print(f"\n{'=' * 100}\n{e['item']}  (kept {e['kept_windows']} overlapping windows: {e['kept_window_idx']} of "
              f"{e['dense_window_idx']})")
        print(f"--- DENSE input ---\n{e['dense_input']}\n--- DENSE answer (3b) ---\n{json.dumps(e['dense_output'], ensure_ascii=False)}")
        print(f"--- GATED input ---\n{e['gated_input']}\n--- GATED answer ---\n{json.dumps(e['gated_output'], ensure_ascii=False)}")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(f"\n{'=' * 100}\noutcomes per gate x model:\n{counts}\nnew judge inputs per gate:\n{pl.DataFrame(per_gate)}")
    print(f"`none` reproduces 3b: statuses identical, all {sum(it['status'] == 'judge' for it in none_items)} inputs cached")
    print(f"estimate: {json.dumps(est, indent=1)}\nexamples judged: {json.dumps(summ)}\nrun: {run}")
    return 0


def cmd_judge(s: Settings, args) -> int:
    """Judge every gated item. Distinct uncached inputs are judged first, one call each (the same gated
    input often appears under several gates; judging them concurrently could bill one input twice),
    then all items are resolved, every one a cache hit."""
    gi, c = s.eval.gate_impact, s.eval.caption_metrics
    P = prepare(s)
    items, keys, cached = P["items"], P["keys"], P["cached"]
    first: dict[str, dict] = {}
    for it in items:
        if it["status"] == "judge" and keys[it["item_id"]] not in cached:
            first.setdefault(keys[it["item_id"]], it)
    est = len(first) * c.judge_per_call_usd
    print(f"{sum(it['status'] == 'judge' for it in items)} judge items, {len(first)} distinct inputs not cached; "
          f"estimate ${est:.2f} at ${c.judge_per_call_usd}/call")
    if est > s.judge.cost_confirm_usd and not args.yes:
        raise SystemExit(f"estimate above judge.cost_confirm_usd ({s.judge.cost_confirm_usd}); rerun with --yes")
    run = start_run(s.paths.runs, impact_runs_folder(RUNS, "judge"), RUNS)
    _, billed = run_judge(s, list(first.values()))
    rows, summ = run_judge(s, items)
    if summ["billed_calls"]:
        raise SystemExit(f"second pass billed {summ['billed_calls']} calls: cache not filled by the first pass")
    extra = {it["item_id"]: {"gate": it["gate"], "n_windows_dense": it["n_windows_dense"],
                             "judge_key": keys.get(it["item_id"])} for it in items}
    res = (pl.DataFrame([{**r, **extra[r["item_id"]]} for r in rows])
           .join(P["events"].select("event_id", "video_id", "category", "event_idx", "start", "end", "duration",
                                    "bucket", "label", "user_unsure", "sentence"), on="event_id", how="left"))
    res.write_parquet(run / "judge_results.parquet")
    res.drop("reason", "sentence").write_csv(run / "judge_results.csv")
    outcome_counts(items).write_csv(run / "outcome_counts.csv")
    write_json_atomic({"git": git_info(), "config_sha256": sha256(ROOT / "configs" / "default.yaml"),
                       "judge": {"model": s.judge.selected, "prompt_version": s.judge.prompt_version,
                                 "prompt_sha256": summ["prompt_sha256"]},
                       "dense_judge_run": gi.caption_judge_run.name,
                       "dense_judge_results_sha256": sha256(gi.caption_judge_run / "judge_results.parquet"),
                       "shortlist": P["checks"], "none_reproduces_3b": True,
                       "billing_pass": billed, "resolve_pass": summ}, run / "manifest.json")
    print(json.dumps({"billing_pass": billed, "resolve_pass": summ}, indent=1))
    print(f"run: {run}")
    return 1 if billed["judge_failures"] or summ["judge_failures"] else 0


# ---------------------------------------------------------------- Parts B-F: pure helpers


def counts_as_described(status: str, described: bool | None) -> bool:
    """Described = judged and the judge said yes. `gated_out` and `no_captions` are not described."""
    return status == "judge" and bool(described)


def in_denominator(status: str) -> bool:
    """Only 3b's grid ceiling (`no_window`) leaves the denominator; a gated-out event stays in it,
    because losing it is exactly the cost of the gate."""
    return status != "no_window"


def keep_filter(df: pl.DataFrame, keep: set[tuple[str, int]]) -> pl.DataFrame:
    """Rows of a (video_id, window_idx) table that the gate keeps."""
    k = pl.DataFrame(sorted(keep), schema={"video_id": pl.String, "window_idx": df.schema["window_idx"]}, orient="row")
    return df.join(k, on=["video_id", "window_idx"], how="semi")


def gemini_cost(windows: pl.DataFrame, price: dict, footage_h: float) -> dict:
    """Cost of these windows' recorded tokens: input at the input price, output + thinking at the
    output price. Divided by ALL footage hours: a skipped window's footage was still recorded, so a
    gate that skips half the windows halves the cost per camera-day."""
    tin = int(windows["prompt_tokens"].sum())
    tout = int(windows["output_tokens"].sum() + windows["thinking_tokens"].fill_null(0).sum())
    cost = (tin * float(price["input"]) + tout * float(price["output"])) / 1e6
    return {"cost_usd": cost, "per_footage_hour": cost / footage_h, "per_camera_day": cost / footage_h * 24}


def pareto_mask(cost: list[float], value: list[float]) -> list[bool]:
    """True where no other point is at least as cheap AND at least as good, strictly better on one."""
    return [not any(co <= ci and vo >= vi and (co < ci or vo > vi) for co, vo in zip(cost, value))
            for ci, vi in zip(cost, value)]


def busy_windows(events: pl.DataFrame, windows: pl.DataFrame, min_overlap_s: float) -> set[tuple[str, int]]:
    """Windows that overlap at least one UCA event by >= min(min_overlap_s, duration): "something
    annotated happens here". The rest are this stage's quiet windows. Defined by the labels, not by
    any gate's signal, so it can't favour one gate."""
    by_vid: dict[str, list[dict]] = {}
    for r in windows.select("video_id", "window_idx", "start", "end").iter_rows(named=True):
        by_vid.setdefault(r["video_id"], []).append(r)
    return {(e["video_id"], w["window_idx"]) for e in events.iter_rows(named=True)
            for w in overlapping_windows(by_vid.get(e["video_id"], []), e["start"], e["end"], min_overlap_s)}


def still_keep_rate(gate: GateSettings, stride_s: float) -> float | None:
    """Share of windows a gate keeps on truly still footage (no pixel changes, nothing detected).
    Any gate that needs motion keeps only its heartbeat windows: one every heartbeat_s, i.e.
    stride_s / heartbeat_s of all windows (6 s / 30 s = 1 in 5). None for detector-only gates: on a
    still scene with a parked car they keep every window, so "still" doesn't pin their rate down."""
    if gate.mode == "none":
        return 1.0
    if gate.mode == "detector":
        return None
    return min(1.0, stride_s / gate.heartbeat_s) if gate.heartbeat else 0.0


def project_per_day(windows_per_day: float, share: float, keep_busy: float, keep_quiet: float,
                    cost_busy: float, cost_quiet: float) -> float:
    """Cost per camera-day for a camera whose windows are `share` busy: windows/day x (busy share x
    busy keep rate x cost per kept busy window + quiet share x quiet keep rate x cost per kept quiet
    window). Example: 14,400 windows/day, 10% busy, `default` keeps 78% busy / 44% quiet at
    ~$0.0035 / ~$0.0030 per window -> 14,400 x (0.1 x 0.78 x 0.0035 + 0.9 x 0.44 x 0.0030) = ~$21."""
    return windows_per_day * (share * keep_busy * cost_busy + (1 - share) * keep_quiet * cost_quiet)


def latest_gate_impact_run(s: Settings, step: str) -> Path:
    run = newest_run(s.paths.runs / impact_runs_folder(RUNS, step))
    if run is None:
        raise SystemExit(f"no run under runs/{impact_runs_folder(RUNS, step)}/")
    return run


LOST_REASON = {"gated_out": "gated_out", "no_captions": "no_captions", "judge": "judge_no"}


# ---------------------------------------------------------------- Parts B-F: metrics


def cmd_metrics(s: Settings, args) -> int:
    from anveshan.eval.caption_metrics import (
        load_windows,
        person_max_conf,
        reliability_cost,
        window_events,
    )
    from anveshan.eval.caption_stats import (
        is_quiet,
        paired_bootstrap,
        ratio,
        union_seconds,
    )
    from anveshan.eval.gate_impact_plots import tradeoff

    gi, c = s.eval.gate_impact, s.eval.caption_metrics
    jrun = latest_gate_impact_run(s, "judge")
    P = prepare(s)
    run = start_run(s.paths.runs, impact_runs_folder(RUNS, "metrics"), RUNS)
    gates, kept, events, caps = P["gates"], P["kept"], P["events"], P["caps"]
    gids, models = list(gates), ["qwen", "gemini"]
    entries = {e.id: e for e in gi.shortlist}
    vids = [e.video_id for e in load_videos(s, c.split)]
    cat_of = {e.video_id: e.category for e in load_videos(s, c.split)}
    wins, evs = load_windows(s), window_events(s)
    n_total = wins["gemini"].height
    ref1b = {r["setting_id"]: r for r in stage1b_settings(s).iter_rows(named=True)}

    res = pl.read_parquet(jrun / "judge_results.parquet")
    if set(res["item_id"]) != {it["item_id"] for it in P["items"]}:
        raise SystemExit(f"{jrun.name} does not hold the current shortlist's items: rerun `judge`")
    res = res.with_columns(
        pl.Series("desc", [counts_as_described(a, b) for a, b in zip(res["status"], res["described"])]),
        pl.Series("elig", [in_denominator(a) for a in res["status"]]))
    dense = res.filter(pl.col("gate") == "none").select("event_id", "model", pl.col("desc").alias("dense_desc"),
                                                        pl.col("reason").alias("dense_reason"))
    x = res.join(dense, on=["event_id", "model"])
    xr = {(r["gate"], r["model"], r["event_id"]): r for r in x.iter_rows(named=True)}
    ev_by_vid: dict[str, list[dict]] = {}
    for e in events.iter_rows(named=True):
        ev_by_vid.setdefault(e["video_id"], []).append(e)

    # ---- per-video counts for every (gate, model): ratio-of-sums metrics, bootstrap-ready
    stats: dict[str, dict[str, dict]] = {}
    for gid in gids:
        kv: dict[str, set[int]] = {}
        for v, i in kept[gid]:
            kv.setdefault(v, set()).add(i)
        for m in models:
            key = f"{gid}|{m}"
            stats[key] = {}
            wk = {k[0]: g for k, g in keep_filter(wins[m], kept[gid]).partition_by("video_id", as_dict=True).items()}
            wall = {k[0]: g for k, g in wins[m].partition_by("video_id", as_dict=True).items()}
            for v in vids:
                wv = wk.get(v, wins[m].clear())
                ok = wv.filter(pl.col("status") == "ok")
                rows = [xr[(gid, m, e["event_id"])] for e in ev_by_vid.get(v, [])]
                el = [r for r in rows if r["elig"]]
                an_hit = an_n = 0
                for e in ev_by_vid.get(v, []):
                    if e["label"] != "anomaly":
                        continue
                    if not overlapping_windows(caps[m].get(v, []), e["start"], e["end"], c.min_overlap_s):
                        continue  # grid ceiling: excluded, as in 3b (none on dev)
                    ws = overlapping_windows([w for w in caps[m].get(v, []) if w["window_idx"] in kv.get(v, set())],
                                             e["start"], e["end"], c.min_overlap_s)
                    an_n += 1
                    an_hit += any(w["status"] == "ok" and any(z.get("anomaly") for z in evs[m].get((v, w["window_idx"]), []))
                                  for w in ws)
                flagged = [(r["start"], r["end"]) for r in ok.filter(pl.col("any_anomaly")).iter_rows(named=True)]
                stats[key][v] = {
                    "normal_video": cat_of[v] == NORMAL_CATEGORY,
                    "rec_n": sum(r["desc"] for r in el), "rec_d": len(el),
                    "arec_n": sum(r["desc"] for r in el if r["label"] == "anomaly"),
                    "arec_d": sum(r["label"] == "anomaly" for r in el),
                    "cap_n": sum(r["n_caption_events"] for r in el),
                    "an_hit": an_hit, "an_n": an_n,
                    "ev": int(ok["n_events"].sum()), "win": ok.height, "win0": int((ok["n_events"] == 0).sum()),
                    "flag_sec": union_seconds(flagged),
                    "foot_sec": union_seconds([(r["start"], r["end"]) for r in wall[v].iter_rows(named=True)]),
                    "kept": wv.height, "total": wall[v].height,
                }

    def rs(num: str, den: str):
        def f(key: str, vl: list[str]) -> float:
            return ratio(sum(stats[key][v][num] for v in vl), sum(stats[key][v][den] for v in vl))
        return f

    def fa_per_hour(key: str, vl: list[str]) -> float:
        sel = [stats[key][v] for v in vl if stats[key][v]["normal_video"]]
        return ratio(sum(x["flag_sec"] for x in sel), sum(x["foot_sec"] for x in sel) / 3600)

    metric_fns = {"caption_recall": rs("rec_n", "rec_d"), "caption_recall_anomaly_events": rs("arec_n", "arec_d"),
                  "captions_shown_mean": rs("cap_n", "rec_d"), "anomaly_event_recall": rs("an_hit", "an_n"),
                  "events_per_window": rs("ev", "win"), "share_windows_zero_events": rs("win0", "win"),
                  "normal_false_alarm_seconds_per_hour": fa_per_hour}
    M = {name: {key: f(key, vids) for key in stats} for name, f in metric_fns.items()}

    # ---- the dense reference must equal Stage 3b
    m3b = json.loads((gi.caption_metrics_run / "metrics.json").read_text())
    rc = reliability_cost(s, wins, evs)
    for m in models:
        for name in ("caption_recall", "caption_recall_anomaly_events", "anomaly_event_recall", "events_per_window"):
            if abs(M[name][f"none|{m}"] - m3b["metrics"][name][m]) > 1e-12:
                raise SystemExit(f"dense {name} for {m} differs from 3b: {M[name][f'none|{m}']} vs {m3b['metrics'][name][m]}")
    footage_h = rc["gemini"]["footage_hours"]

    # ---- Part D: cost per gate (+ heartbeat floor)
    prices = c.gemini_prices
    cost = {gid: {p: gemini_cost(keep_filter(wins["gemini"], kept[gid]), prices[p], footage_h) for p in prices}
            for gid in gids}
    if abs(cost["none"]["steady"]["per_camera_day"] - rc["gemini"]["cost_per_camera_day_steady"]) > 1e-9:
        raise SystemExit("dense Gemini cost differs from 3b")
    qwen_gpu_dense = rc["qwen"]["gpu_hours_per_camera_day"]
    hb_keys = set(P["stage1_windows"].filter("is_heartbeat").select("video_id", "window_idx").iter_rows())
    hb_cost = {p: gemini_cost(keep_filter(wins["gemini"], hb_keys), prices[p], footage_h) for p in prices}
    heartbeat_floor = {"heartbeat_s": s.gate.heartbeat_s, "heartbeat_windows": len(hb_keys), "total_windows": n_total,
                       "gemini_usd_per_camera_day": {p: hb_cost[p]["per_camera_day"] for p in prices},
                       "qwen_gpu_hours_per_camera_day": qwen_gpu_dense * len(hb_keys) / n_total}


    # ---- Part D: cost sensitivity to how busy the camera is. Recall is per event and does not depend on
    # how much quiet footage surrounds an event; cost does, and dev (UCA clips cut around incidents) is busy.
    S_ = float(c.grid.split("/")[1])
    per_day = 24 * 3600 / S_
    busy = busy_windows(events, wins["gemini"], c.min_overlap_s)
    allw = set(wins["gemini"].select("video_id", "window_idx").iter_rows())
    quiet_w = allw - busy
    qwen_s_per_window = rc["qwen"]["wall_s"] / rc["qwen"]["called_windows"]
    dense_cls = {p: {cls: gemini_cost(keep_filter(wins["gemini"], ks), prices[p], 1.0)["cost_usd"] / len(ks)
                     for cls, ks in (("busy", busy), ("quiet", quiet_w))} for p in prices}
    sens = []
    for gid in gids:
        kb, kq = kept[gid] & busy, kept[gid] & quiet_w
        rate_b, rate_q = len(kb) / len(busy), len(kq) / len(quiet_w)
        still = still_keep_rate(gates[gid], S_)
        for p in prices:
            cb = gemini_cost(keep_filter(wins["gemini"], kb), prices[p], 1.0)["cost_usd"] / len(kb) if kb else 0.0
            cq = gemini_cost(keep_filter(wins["gemini"], kq), prices[p], 1.0)["cost_usd"] / len(kq) if kq else 0.0
            # on still footage the kept quiet windows are heartbeat windows: priced like dense quiet windows
            cq_still = dense_cls[p]["quiet"]
            for share in [*gi.activity_shares, len(busy) / len(allw)]:
                for scen, k_q, c_q in (("uca_quiet", rate_q, cq), ("still", still, cq_still)):
                    if k_q is None:
                        continue
                    sens.append({"gate": gid, "scenario": scen, "price": p, "activity_share": share,
                                 "is_dev_mix": share == len(busy) / len(allw),
                                 "keep_busy": rate_b, "keep_quiet": k_q,
                                 "gemini_usd_per_camera_day": project_per_day(per_day, share, rate_b, k_q, cb, c_q),
                                 "qwen_gpu_hours_per_camera_day": per_day * (share * rate_b + (1 - share) * k_q)
                                 * qwen_s_per_window / 3600})
    SENS = pl.DataFrame(sens)
    SENS.write_csv(run / "cost_sensitivity.csv")
    sens_meta = {"windows_per_day": per_day, "busy_windows": len(busy), "quiet_windows": len(quiet_w),
                 "dev_activity_share": len(busy) / len(allw), "qwen_gpu_s_per_window": qwen_s_per_window,
                 "dense_gemini_usd_per_window_steady": dense_cls}

    # ---- headline (one row per gate)
    head = []
    for gid in gids:
        e, r1 = entries[gid], ref1b[gid]
        nk = len(kept[gid])
        row = {"gate": gid, "mode": e.mode, "heartbeat": e.heartbeat if e.mode != "none" else None,
               "skip_rate": 1 - nk / n_total, "kept_windows": nk, "coverage_recall@0.5": r1[COVERAGE]}
        for m in models:
            k = f"{gid}|{m}"
            row[f"{m}_caption_recall"] = M["caption_recall"][k]
            row[f"{m}_share_of_dense"] = M["caption_recall"][k] / M["caption_recall"][f"none|{m}"]
            row[f"{m}_caption_recall_anomaly_events"] = M["caption_recall_anomaly_events"][k]
            row[f"{m}_anomaly_event_recall"] = M["anomaly_event_recall"][k]
            row[f"{m}_captions_shown_mean"] = M["captions_shown_mean"][k]
        for p in prices:
            row[f"gemini_usd_per_camera_day_{p}"] = cost[gid][p]["per_camera_day"]
            row[f"gemini_usd_per_footage_hour_{p}"] = cost[gid][p]["per_footage_hour"]
        row["qwen_gpu_hours_per_camera_day"] = qwen_gpu_dense * nk / n_total
        head.append(row)
    H = pl.DataFrame(head)
    for m, cost_col in (("gemini", "gemini_usd_per_camera_day_steady"), ("qwen", "qwen_gpu_hours_per_camera_day")):
        for ycol, tag in ((f"{m}_caption_recall", "recall"), (f"{m}_anomaly_event_recall", "anomaly")):
            H = H.with_columns(pl.Series(f"pareto_{m}_{tag}", pareto_mask(H[cost_col].to_list(), H[ycol].to_list())))
    H.write_csv(run / "headline.csv")

    # ---- outcomes, lost and gained events, coverage vs caption recall
    oc, cov = [], []
    n_events = events.height
    for gid in gids:
        g = x.filter(pl.col("gate") == gid)
        gated_out = g.filter((pl.col("model") == "gemini") & (pl.col("status") == "gated_out")).height
        crow = {"gate": gid, "skip_rate": 1 - len(kept[gid]) / n_total,
                "coverage_recall@0.5": ref1b[gid][COVERAGE], "coverage_recall_any": ref1b[gid]["recall_any"],
                "events_with_kept_window": (n_events - gated_out) / n_events}
        for m in models:
            gm = g.filter(pl.col("model") == m)
            lost = gm.filter(pl.col("dense_desc") & ~pl.col("desc"))
            gained = gm.filter(~pl.col("dense_desc") & pl.col("desc"))
            oc.append({"gate": gid, "model": m, "events": gm.height,
                       **{o: gm.filter(pl.col("status") == o).height for o in ("gated_out", "no_captions", "judge")},
                       "judge_yes": gm.filter((pl.col("status") == "judge") & pl.col("desc")).height,
                       "judge_no": gm.filter((pl.col("status") == "judge") & ~pl.col("desc")).height,
                       "described": int(gm["desc"].sum()), "dense_described": int(gm["dense_desc"].sum()),
                       "lost": lost.height, "lost_gated_out": lost.filter(pl.col("status") == "gated_out").height,
                       "lost_no_captions": lost.filter(pl.col("status") == "no_captions").height,
                       "lost_judge_no": lost.filter(pl.col("status") == "judge").height, "gained": gained.height})
            # of the events this model described dense: how many still have a kept window (the most the
            # gate could keep) and how many are still described (what it does keep)
            crow[f"{m}_dense_described_with_kept_window"] = ratio(
                gm.filter(pl.col("dense_desc") & (pl.col("status") != "gated_out")).height, int(gm["dense_desc"].sum()))
            crow[f"{m}_still_described"] = ratio(gm.filter(pl.col("dense_desc") & pl.col("desc")).height,
                                                 int(gm["dense_desc"].sum()))
            crow[f"{m}_gained"] = gained.height
        cov.append(crow)
    OC, COV = pl.DataFrame(oc), pl.DataFrame(cov)
    OC.write_csv(run / "outcome_counts.csv")
    COV.write_csv(run / "coverage_vs_caption_recall.csv")
    cols = ["gate", "event_id", "video_id", "category", "label", "duration", "bucket", "reason", "n_windows",
            "n_windows_dense", "sentence", "gated_reason", "dense_reason"]
    for m in models:
        xm = x.filter((pl.col("model") == m) & (pl.col("gate") != "none")).with_columns(
            pl.col("status").replace_strict(LOST_REASON, default=None).alias("lost_reason"),
            pl.col("reason").alias("gated_reason"))
        order = pl.col("gate").replace_strict({g: i for i, g in enumerate(gids)})
        (xm.filter(pl.col("dense_desc") & ~pl.col("desc")).with_columns(pl.col("lost_reason").alias("reason"))
         .sort(order, "event_id").select(cols).rename({"n_windows": "kept_overlapping", "n_windows_dense": "overlapping"})
         .write_csv(run / f"lost_events_{m}.csv"))
        (xm.filter(~pl.col("dense_desc") & pl.col("desc")).with_columns(pl.lit("judge_yes").alias("reason"))
         .sort(order, "event_id").select(cols).rename({"n_windows": "kept_overlapping", "n_windows_dense": "overlapping"})
         .write_csv(run / f"gained_events_{m}.csv"))

    # ---- recall by group
    grp = []
    groups = [("all", None, None), ("label", "anomaly", pl.col("label") == "anomaly"),
              ("label", "normal", pl.col("label") == "normal")]
    groups += [("category", cat, pl.col("category") == cat) for cat in sorted(events["category"].unique())]
    groups += [("duration", b, pl.col("bucket") == b) for b in ["<2s", "2-8s", ">8s"]]
    for gid in gids:
        for m in models:
            gm = x.filter((pl.col("gate") == gid) & (pl.col("model") == m) & pl.col("elig"))
            for group, value, expr in groups:
                sub = gm if expr is None else gm.filter(expr)
                grp.append({"gate": gid, "model": m, "group": group, "value": value or "all", "events": sub.height,
                            "described": int(sub["desc"].sum()), "recall": ratio(sub["desc"].sum(), sub.height),
                            "dense_described": int(sub["dense_desc"].sum()),
                            "dense_recall": ratio(sub["dense_desc"].sum(), sub.height),
                            "captions_shown_mean": sub["n_caption_events"].mean() if sub.height else None})
    pl.DataFrame(grp).write_csv(run / "recall_by_group.csv")

    # ---- Part C: other metrics on kept windows, and the hallucination proxy's survivors
    flagged3b = pl.read_csv(gi.caption_metrics_run / "flagged_windows.csv")
    pmax = person_max_conf(s, wins["qwen"])
    quiet = {(r["video_id"], r["window_idx"]) for r in wins["qwen"].iter_rows(named=True)
             if is_quiet(pmax[(r["video_id"], r["window_idx"])], r["motion"], c.person_min_conf, s.gate.motion.threshold)}
    other = []
    for gid in gids:
        for m in models:
            k = f"{gid}|{m}"
            fl = {(r["video_id"], r["window_idx"]) for r in flagged3b.filter(pl.col("model") == m).iter_rows(named=True)}
            other.append({"gate": gid, "model": m, "kept_windows": len(kept[gid]),
                          "events_per_window": M["events_per_window"][k],
                          "share_windows_zero_events": M["share_windows_zero_events"][k],
                          "anomaly_event_recall": M["anomaly_event_recall"][k],
                          "anomaly_events_hit": sum(st["an_hit"] for st in stats[k].values()),
                          "anomaly_events": sum(st["an_n"] for st in stats[k].values()),
                          "normal_false_alarm_seconds_per_hour": M["normal_false_alarm_seconds_per_hour"][k],
                          "normal_videos_any_flag": sum(st["flag_sec"] > 0 for st in stats[k].values() if st["normal_video"]),
                          "quiet_windows_kept": len(quiet & kept[gid]), "quiet_windows_dense": len(quiet),
                          "flagged_windows_kept": len(fl & kept[gid]), "flagged_windows_dense": len(fl)})
    OT = pl.DataFrame(other)
    OT.write_csv(run / "other_metrics.csv")

    # ---- Part E: paired bootstrap over videos (one function, same seed -> the same resamples everywhere)
    n, seed = c.bootstrap_resamples, c.seed
    rec = metric_fns["caption_recall"]

    def drop(key: str, vl: list[str]) -> float:
        m = key.split("|")[1]
        return rec(key, vl) - rec(f"none|{m}", vl)

    boot = []

    def add_boot(gid, comparison, metric, model, f, a, b):
        bt = paired_bootstrap(vids, f, n, seed, models=(a, b))
        boot.append({"gate": gid, "comparison": comparison, "metric": metric, "model": model, "a": f(a, vids),
                     "b": f(b, vids), "diff": bt["diff"], "ci_low": bt["ci_low"], "ci_high": bt["ci_high"],
                     "valid_resamples": bt["valid_resamples"]})

    for gid in gids:
        if gid != "none":
            for m in models:
                for name in ("caption_recall", "anomaly_event_recall"):
                    add_boot(gid, "gated_minus_dense", name, m, metric_fns[name], f"{gid}|{m}", f"none|{m}")
        add_boot(gid, "qwen_minus_gemini", "caption_recall", "both", rec, f"{gid}|qwen", f"{gid}|gemini")
        if gid != "none":
            add_boot(gid, "qwen_drop_minus_gemini_drop", "caption_recall", "both", drop, f"{gid}|qwen", f"{gid}|gemini")
    B = pl.DataFrame(boot)
    B.write_csv(run / "bootstrap.csv")

    # ---- Part F: plots
    tradeoff(H, "recall", "Caption recall", run / "tradeoff_caption_recall.png")
    tradeoff(H, "anomaly", "Anomaly-event recall", run / "tradeoff_anomaly_event_recall.png")

    out = {"judge_run": jrun.name, "dense": {m: {name: M[name][f"none|{m}"] for name in metric_fns} for m in models},
           "dense_matches_3b": True, "footage_hours": footage_h, "total_windows": n_total,
           "dense_cost": {"gemini_usd_per_camera_day": {p: cost["none"][p]["per_camera_day"] for p in prices},
                          "qwen_gpu_hours_per_camera_day": qwen_gpu_dense,
                          "qwen_basis": {k: rc["qwen"][k] for k in ("called_windows", "called_footage_hours", "wall_s",
                                                                    "gpu_s_per_footage_hour")}},
           "heartbeat_floor": heartbeat_floor, "cost_sensitivity": sens_meta, "metrics": M}
    write_json_atomic(out, run / "metrics.json")
    pl.DataFrame([{"video_id": v, "key": k, **stats[k][v]} for k in stats for v in vids]).write_csv(run / "per_video_stats.csv")

    W, S = (float(z) for z in c.grid.split("/"))
    gt = grid_tag(W, S)
    st1_files = [video_dir(s, v, s.captioning.windows_from) / f"windows_{gt}.parquet" for v in vids]
    files = [labels_path(c), *[tables_dir(s.paths.captions, tag, gt, c.split) / f for tag in model_tags(s).values()
                               for f in ("windows.parquet", "events.parquet")],
             gi.caption_judge_run / "judge_results.parquet", gi.caption_metrics_run / "flagged_windows.csv",
             jrun / "judge_results.parquet", gi.gate_eval_run / "settings.csv", *st1_files]
    write_json_atomic({
        "git": git_info(), "config_sha256": sha256(ROOT / "configs" / "default.yaml"),
        "shortlist": [{**entries[g].model_dump(exclude_none=True), **{k: v for k, v in ch.items() if k != "id"}}
                      for g, ch in zip(gids, P["checks"])],
        "judge": {"model": s.judge.selected, "prompt_version": s.judge.prompt_version},
        "labels": {"file": str(labels_path(c).relative_to(ROOT)), "version": c.labels_version},
        "prices": prices, "seed": seed, "bootstrap_resamples": n, "split": c.split, "grid": c.grid,
        "detector": Path(s.captioning.windows_from).stem, "judge_run": jrun.name,
        "dense_judge_run": gi.caption_judge_run.name, "dense_metrics_run": gi.caption_metrics_run.name,
        "stage1b_run": gi.gate_eval_run.name,
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in files},
    }, run / "manifest.json")

    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        print(H.select("gate", "skip_rate", "coverage_recall@0.5", "gemini_caption_recall", "gemini_share_of_dense",
                       "qwen_caption_recall", "qwen_share_of_dense", "gemini_anomaly_event_recall",
                       "qwen_anomaly_event_recall", "gemini_usd_per_camera_day_steady", "qwen_gpu_hours_per_camera_day"))
        print(OC)
        print(B.filter(pl.col("comparison") != "gated_minus_dense").select("gate", "comparison", "diff", "ci_low", "ci_high"))
    print(f"heartbeat floor: {json.dumps(heartbeat_floor)}\nrun: {run}")
    return 0


# ---------------------------------------------------------------- report


def _pct(x, d: int = 0) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def _f(x, d: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def _ci(r: dict, d: int = 3) -> str:
    return f"{r['diff']:+.{d}f} [{r['ci_low']:+.{d}f}, {r['ci_high']:+.{d}f}]"


def cmd_report(s: Settings, args) -> int:
    c = s.eval.caption_metrics
    run = latest_gate_impact_run(s, "metrics")
    J = json.loads((run / "metrics.json").read_text())
    H = pl.read_csv(run / "headline.csv")
    OC = pl.read_csv(run / "outcome_counts.csv")
    COV = pl.read_csv(run / "coverage_vs_caption_recall.csv")
    GRP = pl.read_csv(run / "recall_by_group.csv")
    OT = pl.read_csv(run / "other_metrics.csv")
    B = pl.read_csv(run / "bootstrap.csv")
    lost = {m: pl.read_csv(run / f"lost_events_{m}.csv") for m in ("qwen", "gemini")}
    gained = {m: pl.read_csv(run / f"gained_events_{m}.csv") for m in ("qwen", "gemini")}
    gids = H["gate"].to_list()
    num = {g: i + 1 for i, g in enumerate(gids)}
    hrow = {r["gate"]: r for r in H.iter_rows(named=True)}
    prices = c.gemini_prices
    dense_usd = hrow["none"]["gemini_usd_per_camera_day_steady"]
    hb = J["heartbeat_floor"]
    q, g = "qwen", "gemini"
    L: list[str] = []
    w = L.append

    def name(gid: str) -> str:
        return f"{num[gid]} `{gid}`"

    w("# Stage 3c — Gate impact on captions and cost (Qwen3-VL-8B and Gemini 3.8 Flash)\n")
    w(f"Dev split, 32 videos, 239 UCA events, 8/6 grid, windows from `{Path(s.captioning.windows_from).stem}`. "
      f"{len(gids)} gates from Stage 1b, applied to Stage 3b's dense captions (no new captioning). Judge "
      f"`{s.judge.selected}`, prompt v{s.judge.prompt_version}; labels `{labels_path(c).name}`. Run `{run.name}` "
      f"(judge run `{J['judge_run']}`). Gate numbers match the plots.\n")

    w("## Headline, one sentence per gate\n")
    w(f"Dense reference: Gemini caption recall {_f(hrow['none']['gemini_caption_recall'])}, Qwen "
      f"{_f(hrow['none']['qwen_caption_recall'])}, Gemini ${dense_usd:.2f} per camera-day (steady price "
      f"${prices['steady']['input']}/${prices['steady']['output']} per 1M input/output tokens).\n")
    for gid in gids[1:]:
        r = hrow[gid]
        w(f"- **{name(gid)}** skips {_pct(r['skip_rate'])} of windows, keeps {_pct(r['gemini_share_of_dense'])} of "
          f"Gemini's dense caption recall ({_pct(r['qwen_share_of_dense'])} for Qwen), and cuts Gemini's cost from "
          f"${dense_usd:.2f} to ${r['gemini_usd_per_camera_day_steady']:.2f} per camera-day.")
    w("")

    w("## Per-gate table\n")
    w("Recall = events described / 239 (a gated-out event counts as not described). Anomaly-event recall = share of "
      "the 41 anomaly-labelled events where a kept overlapping window has an `anomaly = true` caption event. "
      "Gemini cost is the kept windows' recorded tokens; Qwen GPU-hours are scaled by the kept-window share "
      "(indicative, see caveats). ★ = Pareto-optimal for that model on caption recall vs its own cost.\n")
    w("| # | Gate | Skip | Kept windows | Gemini recall (share of dense) | Qwen recall (share of dense) | "
      "Gemini anomaly-event recall | Qwen anomaly-event recall | Gemini $/camera-day | Qwen GPU-h/camera-day |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for gid in gids:
        r = hrow[gid]
        st = lambda m, r=r: " ★" if r[f"pareto_{m}_recall"] else ""
        w(f"| {num[gid]} | `{gid}` | {_pct(r['skip_rate'], 1)} | {r['kept_windows']} | "
          f"{_f(r['gemini_caption_recall'])} ({_pct(r['gemini_share_of_dense'])}){st(g)} | "
          f"{_f(r['qwen_caption_recall'])} ({_pct(r['qwen_share_of_dense'])}){st(q)} | "
          f"{_f(r['gemini_anomaly_event_recall'])} | {_f(r['qwen_anomaly_event_recall'])} | "
          f"${r['gemini_usd_per_camera_day_steady']:.2f} | {_f(r['qwen_gpu_hours_per_camera_day'], 2)} |")
    w(f"\nAt the introductory price (${prices['intro']['input']}/${prices['intro']['output']}, until "
      f"{prices['intro']['until']}) every Gemini cost above halves: dense ${hrow['none']['gemini_usd_per_camera_day_intro']:.2f}, "
      f"`default` ${hrow['default']['gemini_usd_per_camera_day_intro']:.2f} per camera-day (`headline.csv` has all).\n")
    w("Caption recall on the anomaly-labelled events only, and mean caption events shown to the judge per event:\n")
    w("| # | Gate | Gemini recall, anomaly events | Qwen recall, anomaly events | Gemini captions shown | Qwen captions shown |")
    w("|---|---|---|---|---|---|")
    for gid in gids:
        r = hrow[gid]
        w(f"| {num[gid]} | `{gid}` | {_f(r['gemini_caption_recall_anomaly_events'])} | "
          f"{_f(r['qwen_caption_recall_anomaly_events'])} | {_f(r['gemini_captions_shown_mean'], 1)} | "
          f"{_f(r['qwen_captions_shown_mean'], 1)} |")
    w("")

    w("## Trade-off plots\n")
    w("x = Gemini $ per camera-day at the steady price; y = recall; one point per gate per model. **Qwen is plotted at "
      "Gemini's x for the same gate**, not on a second axis: both models caption exactly the same kept windows, so x "
      "reads as \"how much of the footage this gate sends to a captioner\", and the vertical gap between the two "
      "points of a gate is the model gap at that gate. Qwen's own cost (GPU-hours) is proportional to kept windows, "
      "which orders the gates the same way. Filled = Pareto-optimal for that model (no other gate is both cheaper and "
      "better), hollow = dominated. The step line joins each model's Pareto gates.\n")
    w("![caption recall vs cost](tradeoff_caption_recall.png)\n")
    w("![anomaly-event recall vs cost](tradeoff_anomaly_event_recall.png)\n")
    par = lambda col: ", ".join(str(num[x]) for x in H.filter(pl.col(col))["gate"])
    w(f"Pareto-optimal gates, caption recall: Gemini {par('pareto_gemini_recall')}; Qwen {par('pareto_qwen_recall')}. "
      f"Anomaly-event recall: Gemini {par('pareto_gemini_anomaly')}; Qwen {par('pareto_qwen_anomaly')}. "
      f"Dense (1) is dominated for both models by `mot_dfp90_q10_hb0` (4): same recall, "
      f"{_pct(hrow['mot_dfp90_q10_hb0']['skip_rate'])} fewer windows. The detector-only gates (2, 3) are dominated "
      f"too: they skip less than gate 4 and lose a little.\n")
    w("Anomaly-event recall moves in steps of 1/41 = 0.024 (one event), so its curve is coarse: from gate 9 "
      "(`mot_dfp90_q50_hb0`) up to gate 5 Gemini keeps 29 of its dense 30 hits.\n")

    w("## Coverage recall vs caption recall\n")
    w("Stage 1b scored a gate by *coverage*: recall@0.5 = share of events at least half covered by kept windows. Here "
      "the question is whether the events a captioner described dense are still described. For each model: of the "
      "events it described dense, the share that still has a kept overlapping window (the most a gate can keep) and "
      "the share still described.\n")
    w("| # | Gate | Coverage recall@0.5 (1b) | Coverage, any overlap (1b) | Events with a kept window (≥ min(1 s, dur)) | "
      "Gemini: dense-described with kept window | Gemini: still described | Qwen: dense-described with kept window | "
      "Qwen: still described |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in COV.iter_rows(named=True):
        w(f"| {num[r['gate']]} | `{r['gate']}` | {_f(r['coverage_recall@0.5'])} | {_f(r['coverage_recall_any'])} | "
          f"{_f(r['events_with_kept_window'])} | {_f(r['gemini_dense_described_with_kept_window'])} | "
          f"{_f(r['gemini_still_described'])} | {_f(r['qwen_dense_described_with_kept_window'])} | "
          f"{_f(r['qwen_still_described'])} |")
    d = {r["gate"]: r for r in COV.iter_rows(named=True)}
    o = {(r["gate"], r["model"]): r for r in OC.iter_rows(named=True)}
    w("\nTwo gaps, in opposite directions:\n")
    w(f"- **Coverage@0.5 understates what captions keep.** At `default`, only {_pct(d['default']['coverage_recall@0.5'])} "
      f"of events are half-covered, but {_pct(d['default']['gemini_still_described'])} of Gemini's described events are "
      f"still described. A long event that loses half its windows is usually still described from the half that "
      f"remains (the caption of one window is enough for the judge).")
    w(f"- **Having a kept window is not enough.** At `default`, {_pct(d['default']['gemini_dense_described_with_kept_window'])} "
      f"of Gemini's described events keep at least one window, but {_pct(d['default']['gemini_still_described'])} are "
      f"still described: {o[('default', g)]['lost_judge_no'] + o[('default', g)]['lost_no_captions']} events kept a "
      f"window that does not show the action (the gate dropped the window with the action and kept a quieter one; "
      f"`no_captions` = the kept windows had no caption events). Example: Arson022 #8 \"the man left the room through "
      f"the door\" kept 1 of 2 windows, and the kept one shows him standing at the door, not leaving.")
    w("- Stage 1b's \"any overlap\" and this stage's \"kept window\" differ slightly because 3b's overlap rule needs "
      "≥ min(1 s, duration) of overlap, not any overlap.\n")

    # recall by group
    show = ["none", "default"] + [x for x in gids if x not in ("none", "default")
                                   and (hrow[x]["pareto_gemini_recall"] or hrow[x]["pareto_qwen_recall"])]
    show = sorted(set(show), key=gids.index)
    w("## Recall by duration and category (dense, `default` and the Pareto gates)\n")
    hdr = " | ".join(f"{num[x]}" for x in show)
    for grp, title in (("duration", "By duration bucket"), ("label", "By Part A label"), ("category", "By category")):
        sub = GRP.filter(pl.col("group") == grp)
        for m in (g, q):
            w(f"**{title}, {'Gemini' if m == g else 'Qwen'}** (columns = gate numbers)\n")
            w(f"| | Events | {hdr} |")
            w("|---|---|" + "---|" * len(show))
            vals = sub.filter((pl.col("gate") == "none") & (pl.col("model") == m))["value"].to_list()
            for v in vals:
                cells = []
                for x in show:
                    rr = sub.filter((pl.col("gate") == x) & (pl.col("model") == m) & (pl.col("value") == v)).row(0, named=True)
                    cells.append(_f(rr["recall"], 2))
                ev = sub.filter((pl.col("gate") == "none") & (pl.col("model") == m) & (pl.col("value") == v))["events"][0]
                w(f"| {v} | {ev} | " + " | ".join(cells) + " |")
            w("")
    w("Gates lose recall on events of 2–8 s and over 8 s alike. The six events under 2 s are too few to read anything "
      "from.\n")

    # lost events
    w("## What the gates lose\n")
    w("Lost = described dense, not described under the gate. Reason: `gated_out` (no kept overlapping window), "
      "`no_captions` (kept windows have no caption events), `judge_no` (kept windows have captions, judge says no). "
      "Full lists: `lost_events_qwen.csv`, `lost_events_gemini.csv`.\n")
    w("| # | Gate | Gemini lost: gated_out / no_captions / judge_no | of which anomaly-labelled | Qwen lost: gated_out / "
      "no_captions / judge_no | of which anomaly-labelled |")
    w("|---|---|---|---|---|---|")
    for gid in gids[1:]:
        cell = []
        for m in (g, q):
            r = o[(gid, m)]
            na = lost[m].filter((pl.col("gate") == gid) & (pl.col("label") == "anomaly")).height
            cell += [f"{r['lost']}: {r['lost_gated_out']} / {r['lost_no_captions']} / {r['lost_judge_no']}", str(na)]
        w(f"| {num[gid]} | `{gid}` | " + " | ".join(cell) + " |")
    n_norm = {m: lost[m].filter(pl.col("gate").is_in(gids[1:-1]) & (pl.col("label") == "normal")).height for m in (g, q)}
    n_all = {m: lost[m].filter(pl.col("gate").is_in(gids[1:-1])).height for m in (g, q)}
    w(f"\n**Every lost event up to gate 9 is labelled `normal`** ({n_norm[g]}/{n_all[g]} Gemini, {n_norm[q]}/{n_all[q]} "
      f"Qwen, counted over gates 2–9): people arriving, leaving, walking, a dog crossing, a fire that \"kept burning\". "
      f"These are the lead-up and aftermath around an anomaly, often slow or static, which is exactly what a motion "
      f"gate skips. The first anomaly-labelled losses appear at 59% skip (`mot_dfp90_q75_hb1`: "
      f"{lost[g].filter((pl.col('gate') == 'mot_dfp90_q75_hb1') & (pl.col('label') == 'anomaly')).height} Gemini, "
      f"{lost[q].filter((pl.col('gate') == 'mot_dfp90_q75_hb1') & (pl.col('label') == 'anomaly')).height} Qwen). "
      f"Investigation questions are often about these normal events too (\"when did he leave?\"), so this is a real "
      f"cost, not a free one. At q50 the heartbeat cuts Gemini's losses from {o[('mot_dfp90_q50_hb0', g)]['lost']} to "
      f"{o[('mot_dfp90_q50_hb1', g)]['lost']} (and gated-out events from {o[('mot_dfp90_q50_hb0', g)]['lost_gated_out']} to "
      f"{o[('mot_dfp90_q50_hb1', g)]['lost_gated_out']}) for {hrow['mot_dfp90_q50_hb1']['kept_windows'] - hrow['mot_dfp90_q50_hb0']['kept_windows']} "
      f"more kept windows.\n")
    w("Examples:\n")
    ex = []
    dl = lost[g].filter(pl.col("gate") == "default").sort("event_id")
    for reason in ("gated_out", "no_captions", "judge_no"):
        sub = dl.filter(pl.col("reason") == reason)
        if sub.height:
            ex.append(("Gemini", sub.row(0, named=True)))
    a75 = lost[g].filter((pl.col("gate") == "mot_dfp90_q75_hb1") & (pl.col("label") == "anomaly")).sort("event_id")
    if a75.height:
        ex.append(("Gemini", a75.row(0, named=True)))
    q50 = lost[q].filter((pl.col("gate") == "mot_dfp90_q50_hb1") & (pl.col("reason") == "judge_no")).sort("event_id")
    if q50.height:
        ex.append(("Qwen", q50.row(0, named=True)))
    for who, r in ex:
        why = f" Judge: \"{r['gated_reason']}\"" if r["gated_reason"] else ""
        w(f"- **{r['event_id']}** ({r['category']}, {r['label']}, {r['duration']:.1f} s), {who}, `{r['gate']}`: "
          f"\"{r['sentence']}\" → `{r['reason']}`, kept {r['kept_overlapping']} of {r['overlapping']} overlapping "
          f"windows.{why}")
    w("")

    w("## Gained events (judge churn)\n")
    w("Gained = not described dense, described under the gate. A gate cannot add information, so every gained event is "
      "the judge answering differently on a shorter caption list (example in the dry run: Vandalism038 #3, \"spraying "
      "things on the wall\", became described when windows of plain riding were removed, although the judge itself "
      "noted that no spraying is captioned).\n")
    w("| # | Gate | Gemini gained | Qwen gained |")
    w("|---|---|---|---|")
    for gid in gids[1:]:
        w(f"| {num[gid]} | `{gid}` | {o[(gid, g)]['gained']} | {o[(gid, q)]['gained']} |")
    ga = {m: gained[m].filter(pl.col("label") == "anomaly").height for m in (g, q)}
    w(f"\nGained events are few (0–2 per gate), but {ga[g]} of Gemini's {gained[g].height} and {ga[q]} of Qwen's "
      f"{gained[q].height} gained (gate, event) pairs are anomaly-labelled, and the same event repeats across gates "
      f"(Qwen: Explosion015 #0 \"a white car is still driving with a fire in the back\" in 5 gates). That is why "
      f"caption recall on anomaly events can *rise* under a gate (Qwen 0.341 dense → 0.366 at `default`): it is judge "
      f"noise, not an improvement. `gained_events_*.csv` lists them.\n")

    w("## Other metrics on kept windows (Part C)\n")
    w("| # | Gate | Model | Kept windows | Events per window | Windows with 0 events | Anomaly events hit | "
      "Quiet windows kept (of 175) | Flagged windows kept (of dense) |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in OT.iter_rows(named=True):
        w(f"| {num[r['gate']]} | `{r['gate']}` | {r['model']} | {r['kept_windows']} | {_f(r['events_per_window'], 2)} | "
          f"{_pct(r['share_windows_zero_events'])} | {r['anomaly_events_hit']}/{r['anomaly_events']} | "
          f"{r['quiet_windows_kept']} | {r['flagged_windows_kept']}/{r['flagged_windows_dense']} |")
    nfa = OT["normal_false_alarm_seconds_per_hour"].max()
    w(f"\n**Normal videos:** 0 false alarms dense, so 0 under every gate (max over gates and models: {nfa:g} s/h; a gate "
      f"only removes windows).\n")
    w("Events per window rise and empty windows fall as gates get stricter, because the gates drop quiet windows. That "
      "is a change in *which* windows are counted, not in the captioners.\n")
    w("**The hallucination proxy cannot compare gates.** 3b's quiet windows are by definition windows with no person "
      "detection that the default motion gate would skip, so every motion gate removes them, except where the "
      "heartbeat keeps one. The falling counts above measure the same thing the gate filters on; they are not an "
      "improvement in the captioners. They do say how many of the known hallucinations a gated index would still "
      "contain.\n")

    w("## Cost and speed (Part D)\n")
    w(f"- **Gemini** costs above use each kept window's recorded input, output and thinking tokens, divided by all "
      f"{J['footage_hours']:.3f} footage hours (skipped footage is still recorded), × 24.")
    w(f"- **Heartbeat floor.** With the heartbeat on, one window every {hb['heartbeat_s']:g} s is always kept: "
      f"{hb['heartbeat_windows']} of {hb['total_windows']} dev windows ({_pct(hb['heartbeat_windows'] / hb['total_windows'])}). "
      f"No heartbeat gate can cost less than **${hb['gemini_usd_per_camera_day']['steady']:.2f} per camera-day** "
      f"(intro ${hb['gemini_usd_per_camera_day']['intro']:.2f}) or {hb['qwen_gpu_hours_per_camera_day']:.2f} Qwen "
      f"GPU-hours, even on a camera where nothing happens.")
    qb = J["dense_cost"]["qwen_basis"]
    w(f"- **Qwen (indicative).** Dense {J['dense_cost']['qwen_gpu_hours_per_camera_day']:.3f} GPU-hours per camera-day "
      f"from 3b ({qb['called_windows']} windows in {qb['wall_s']:.0f} s wall clock at 16 concurrent requests), scaled by "
      f"the kept-window share. This assumes the time per window stays the same at lower load. It may not: with fewer "
      f"windows arriving, vLLM batches fewer requests together and each window can take longer.\n")

    # ---- cost sensitivity
    SENS = pl.read_csv(run / "cost_sensitivity.csv").filter(pl.col("price") == "steady")
    sm = J["cost_sensitivity"]
    shares = sorted(set(SENS.filter(~pl.col("is_dev_mix"))["activity_share"].to_list()))
    w("## How cost depends on how busy the camera is\n")
    w(f"The per-camera-day costs above assume a camera that looks like the dev clips, and the dev clips are UCA videos "
      f"cut around incidents: {_pct(sm['dev_activity_share'])} of their windows overlap an annotated event. A real "
      f"camera is mostly quiet. Recall does not depend on this (it is measured per event, and an event's windows are "
      f"the same however much quiet footage surrounds it), but cost does. So the cost is projected for cameras with "
      f"other activity shares:\n")
    w(f"- **Busy window** = overlaps a UCA event (≥ min(1 s, duration)); {sm['busy_windows']} dev windows. **Quiet** = "
      f"the other {sm['quiet_windows']}. Defined from the labels, not from any gate's signal.")
    w(f"- Cost per camera-day = {sm['windows_per_day']:,.0f} windows/day × (busy share × gate's keep rate on busy windows "
      f"× mean Gemini cost of a kept busy window + quiet share × keep rate on quiet windows × mean cost of a kept quiet "
      f"window). Steady price; `cost_sensitivity.csv` also has the intro price and Qwen GPU-hours.")
    w("- **Scenario A, UCA-like quiet footage:** quiet keep rates as measured on dev. Dev's quiet windows are not "
      "still (people and cars in the background, between annotated events), so gates keep many of them: an upper "
      "estimate for a real camera's quiet hours.")
    w(f"- **Scenario B, truly still quiet footage:** no pixel changes, nothing detected. Every gate that needs motion "
      f"keeps only its heartbeat windows there: 1 in {s.gate.heartbeat_s / float(c.grid.split('/')[1]):g} with heartbeat "
      f"on, none without. Detector-only gates are left out: a parked car in a still scene makes them keep every window, "
      f"so \"still\" does not fix their rate. A lower estimate: real night footage has noise, lighting changes and "
      f"headlights that a motion gate will keep.\n")
    for scen, title in (("uca_quiet", "Scenario A: quiet footage like dev's quiet windows"),
                        ("still", "Scenario B: quiet footage truly still")):
        sub = SENS.filter(pl.col("scenario") == scen)
        w(f"**{title}** — Gemini $ per camera-day (steady price), by share of busy windows\n")
        w("| # | Gate | Keep rate busy | Keep rate quiet | " + " | ".join(f"{_pct(x)} busy" for x in shares)
          + f" | Dev mix ({_pct(sm['dev_activity_share'])}) |")
        w("|---|---|---|---|" + "---|" * (len(shares) + 1))
        for gid in gids:
            rows = sub.filter(pl.col("gate") == gid)
            if rows.is_empty():
                continue
            r0 = rows.row(0, named=True)
            vals = [rows.filter((pl.col("activity_share") - x).abs() < 1e-9)["gemini_usd_per_camera_day"][0] for x in shares]
            dev = rows.filter(pl.col("is_dev_mix"))["gemini_usd_per_camera_day"][0]
            w(f"| {num[gid]} | `{gid}` | {_pct(r0['keep_busy'])} | {_pct(r0['keep_quiet'])} | "
              + " | ".join(f"${v:.2f}" for v in vals) + f" | ${dev:.2f} |")
        w("")
    entries_hb = {e.id: (e.heartbeat if e.mode != "none" else None) for e in s.eval.gate_impact.shortlist}
    a = {r["gate"]: r for r in SENS.filter((pl.col("scenario") == "still") & ((pl.col("activity_share") - 0.10).abs() < 1e-9)).iter_rows(named=True)}
    b = {r["gate"]: r for r in SENS.filter((pl.col("scenario") == "uca_quiet") & ((pl.col("activity_share") - 0.10).abs() < 1e-9)).iter_rows(named=True)}
    if "default" in a and "md_dfp90_q25_c0.3_f1_pva_hb0" in a:
        hb_on = [a[x]["gemini_usd_per_camera_day"] for x in a if x != "none" and entries_hb.get(x)]
        hb_off = [a[x]["gemini_usd_per_camera_day"] for x in a if x != "none" and entries_hb.get(x) is False]
        saved = o[("mot_dfp90_q50_hb0", g)]["lost"] - o[("mot_dfp90_q50_hb1", g)]["lost"]
        w("What changes on a quiet camera (10% busy):\n")
        w(f"- **The heartbeat dominates the cost.** On still footage, every heartbeat gate costs about "
          f"${min(hb_on):.0f}–{max(hb_on):.0f} per camera-day whatever its threshold (`default` ${a['default']['gemini_usd_per_camera_day']:.2f}), because 1 in 5 "
          f"windows is always kept; the same gates without a heartbeat cost "
          f"${min(hb_off):.0f}–{max(hb_off):.0f} "
          f"(`md_dfp90_q25_c0.3_f1_pva_hb0` ${a['md_dfp90_q25_c0.3_f1_pva_hb0']['gemini_usd_per_camera_day']:.2f}). On dev, "
          f"the heartbeat looked cheap (it adds a few dozen windows to busy clips); on a quiet camera it is most of the "
          f"bill. What it buys is recall on slow events (Part B: at q50 it saves {saved} Gemini events) and a regular look "
          f"at the scene.")
        w(f"- **Scenario B flatters the lowest thresholds.** `mot_dfp90_q10_hb0` costs only "
          f"${a['mot_dfp90_q10_hb0']['gemini_usd_per_camera_day']:.2f} there, but its threshold is exactly 0: a window is "
          f"kept if, in at least 10% of its frames, any pixel changes by more than 25 grey levels after blurring. On "
          f"real quiet footage, sensor noise at night, a flickering light or a moving tree does that easily, so this "
          f"gate is the one most likely to behave like scenario A ($"
          f"{b['mot_dfp90_q10_hb0']['gemini_usd_per_camera_day']:.2f}) or worse. Higher thresholds (`default` 0.005, "
          f"q50 0.011) leave a margin for such noise.")
        w("- **The truth for a real camera is between A and B** and depends on how much its quiet hours move (night "
          "noise, trees, traffic in the background). Only long real footage can say where; see Notes for later.\n")

    w("## Paired bootstrap over videos (Part E)\n")
    w(f"{c.bootstrap_resamples} resamples of the 32 dev videos with replacement, seed {c.seed}, the same function as 3b. "
      f"Every quantity in a comparison is recomputed on the same resample, so per-video difficulty cancels. Values: "
      f"difference [95% CI].\n")
    w("**Gated − dense** (negative = the gate loses recall)\n")
    w("| # | Gate | Gemini caption recall | Qwen caption recall | Gemini anomaly-event recall | Qwen anomaly-event recall |")
    w("|---|---|---|---|---|---|")
    bd = {(r["gate"], r["comparison"], r["metric"], r["model"]): r for r in B.iter_rows(named=True)}
    for gid in gids[1:]:
        cells = [_ci(bd[(gid, "gated_minus_dense", met, m)]) for met in ("caption_recall", "anomaly_event_recall")
                 for m in (g, q)]
        w(f"| {num[gid]} | `{gid}` | " + " | ".join(cells) + " |")
    w("\n**Qwen − Gemini caption recall per gate** (does the model gap change under gating?)\n")
    w("| # | Gate | Qwen − Gemini |")
    w("|---|---|---|")
    for gid in gids:
        w(f"| {num[gid]} | `{gid}` | {_ci(bd[(gid, 'qwen_minus_gemini', 'caption_recall', 'both')])} |")
    w("\n**Does gating hurt one model more?** Qwen's drop minus Gemini's drop (drop = gated − dense, so a positive value "
      "means Gemini loses more absolute recall):\n")
    for gid in gids[1:]:
        r = bd[(gid, "qwen_drop_minus_gemini_drop", "caption_recall", "both")]
        sig = "CI excludes 0" if r["ci_low"] > 0 or r["ci_high"] < 0 else "CI includes 0"
        w(f"- {name(gid)}: {_ci(r)} ({sig})")
    w("\nOnly the most aggressive gate separates the models: Gemini loses more *absolute* recall because it has more "
      "to lose. In *relative* terms the two models keep about the same share of their dense recall at every gate "
      "(e.g. `default` 94% vs 93%, `mot_dfp90_q75_hb1` 70% vs 72%), and the Qwen − Gemini gap stays clearly below 0 "
      "at every gate.\n")

    w("## Why the simulation is exact (section 2)\n")
    w("Each window was captioned on its own: `anveshan.caption` builds one job per window from that window's own clip "
      "(the frames in [start, end) only) and a prompt that depends only on the window's duration. The one cross-window "
      "flag, \"is this the video's last window\", is computed before any gate runs. A gated run would therefore send "
      "exactly the kept windows with exactly the same inputs, so gating = dropping the skipped windows' captions from "
      "the dense run. Stronger: the Stage 2 cache key is the clip metadata + model + prompt + request settings, so a "
      "real `--gate config` run would be served the very same captions from the cache, Qwen's included. Only a fresh "
      "re-run would differ, through Qwen's non-zero sampling temperature, and that would happen without a gate too.\n")
    w("Checks run on every command: each gate's config entry reproduces Stage 1b's parameter hash and kept-window "
      "count; the `none` gate reproduces 3b's per-event statuses and every judge input is a cache hit (byte-identical "
      "rendering); the dense recall, anomaly-event recall, events per window and Gemini cost equal 3b's.\n")

    w("## Caveats\n")
    w("- **Judge.** Sonnet 5.5 + prompt v3 agreed with the hand labels 72.5% of the time in 3a. Gated inputs add a new "
      "source of noise: the judge can change its answer when windows are removed (gained events above), so "
      "differences of 1–2 events between gates are within judge noise.")
    w("- **Dev-only thresholds.** The motion thresholds are quantiles of the dev windows' motion, and the shortlist "
      "was chosen on dev; these numbers are optimistic for unseen footage.")
    w("- **Few normal videos** (8, 0.19 h) and 41 anomaly-labelled events: anomaly-event recall moves in steps of 0.024.")
    w("- **Qwen speed scaling** assumes constant time per window at lower load (indicative only).")
    w(f"- **Heartbeat floor**: ${hb['gemini_usd_per_camera_day']['steady']:.2f} per camera-day minimum for any "
      f"heartbeat gate.")
    w("- **Hallucination proxy** is not comparable across gates (see Part C).")
    w("- **Cost per camera-day** in the headline extrapolates 1.1 h of busy dev footage (70% of windows overlap an "
      "event) to 24 h. The sensitivity section projects quieter cameras, but both of its scenarios are assumptions "
      "about quiet footage, not measurements.\n")

    w("## Notes for later\n")
    w("- The gates mostly lose lead-up and aftermath events (arrivals, departures). If investigation questions need "
      "those, a retrieval-level eval should weigh them; a gate that keeps a low-rate sample of quiet windows (a "
      "denser heartbeat) is the obvious knob.")
    w("- Measure Qwen throughput at the kept-window rate of the chosen gate instead of scaling (batching efficiency).")
    w("- The judge's answer changes when windows are removed; a judge-consistency check on gated vs dense inputs "
      "(same event, subset of windows) would bound that noise.")
    w("- **Long-footage check before choosing a gate for deployment.** Run Stage 1 and the shortlisted gates on several "
      "hours of continuous footage from one camera, ideally including night (no captions or labels needed): measure "
      "each gate's real skip rate, how often motion noise (night, rain, trees, headlights) keeps empty windows, and the "
      "real heartbeat share. That places the real cost between scenarios A and B above and tells whether the heartbeat "
      "is worth its floor. Compare gates by absolute threshold, not by dev quantile, there.")
    (run / "summary.md").write_text("\n".join(L) + "\n")
    print(f"wrote {run / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.gate_impact", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["shortlist", "dryrun", "judge", "metrics", "report"])
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    ap.add_argument("--section", default="gate_impact",
                    help="eval config section with the shortlist (gate_impact = Stage 3c, gate_impact_track = Stage 1c); "
                         "runs go to runs/gate/impact/<motion|track>/<step>/")
    ap.add_argument("--config", type=Path, default=None)
    a = ap.parse_args(argv)
    s = load_settings(a.config) if a.config else load_settings()
    if a.section != "gate_impact":  # same code, another shortlist: swap the section in, keep its runs apart
        global RUNS
        RUNS = a.section
        s = s.model_copy(update={"eval": s.eval.model_copy(update={"gate_impact": getattr(s.eval, a.section)})})
    if (s.eval.gate_impact is None or s.eval.caption_metrics is None or s.eval.gate_eval is None
            or s.captioning is None or s.judge is None):
        raise SystemExit("config needs eval.gate_impact, eval.caption_metrics, eval.gate_eval, captioning and judge")
    return {"shortlist": cmd_shortlist, "dryrun": cmd_dryrun, "judge": cmd_judge, "metrics": cmd_metrics, "report": cmd_report}[a.command](s, a)


if __name__ == "__main__":
    sys.exit(main())
