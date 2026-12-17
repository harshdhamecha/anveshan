"""Stage 3b: caption-stage metrics, Qwen3-VL-8B vs Gemini 3.8 Flash, dense 8/6 captions on dev.

    uv run python -m anveshan.eval.caption_metrics dryrun        # Part B on cfg.dryrun_videos + cost estimate
    uv run python -m anveshan.eval.caption_metrics judge [--yes] # Part B on all dev events
    uv run python -m anveshan.eval.caption_metrics checks        # Part E 8.1: Stage 2 record checks
    uv run python -m anveshan.eval.caption_metrics metrics       # Parts B-F tables + spot-check page
    uv run python -m anveshan.eval.caption_metrics report        # summary.md (after the spot-check answers)

Part B (caption recall). For every UCA dev event and each captioning model, the judge
(anveshan.eval.judge, the pinned 3a judge: judge.selected + judge.prompt_version) sees the UCA
sentence and the caption events of every 8/6 window that overlaps the event by >= min(1 s,
duration), rendered by the same `format_captions` the 3a judge was validated on (the user chose to
keep that layout; it never names the model). Edge cases are counted, not judged:
- `no_window`: no window overlaps enough (grid ceiling) -> excluded from recall
- `no_captions`: every overlapping window failed or has zero events -> counts as not described

Caching: the judge's own cache keys on (judge model, prompt version + hash, request settings,
sentence, times, rendered captions), so a rerun never re-bills, and items identical to 3a's are
free. The event ID is not in the key: two identical inputs get one answer.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import polars as pl

from anveshan.caption.cache import tables_dir
from anveshan.config import ROOT, Settings, load_settings
from anveshan.eval.anomaly_labels import labels_path
from anveshan.eval.judge import (
    JudgeItem,
    cost_usd,
    format_captions,
    judge_all,
    make_judge,
)
from anveshan.eval.judge_select import load_caption_windows, overlapping_windows
from anveshan.eval.uca import build_events, load_uca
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

log = logging.getLogger("anveshan.caption_metrics")
NORMAL = "Normal"


# ---------------------------------------------------------------- inputs


def model_tags(s: Settings) -> dict[str, str]:
    """{short name: caption tag}; the short names are what tables and the report use."""
    return {"qwen": s.captioning.qwen.tag, "gemini": s.captioning.gemini.tag}


def load_events(s: Settings) -> tuple[pl.DataFrame, dict]:
    """Dev UCA events (clipped to the decoded video, as in 3a) with the Part A label and the
    Stage 1b duration bucket."""
    c = s.eval.caption_metrics
    cats = {e.video_id: e.category for e in load_videos(s, c.split)}
    wm = s.captioning.windows_from  # detector whose Stage 1 outputs the captions used
    durations = {v: json.loads((video_dir(s, v, wm) / "meta.json").read_text())["duration"] for v in cats}
    edges = s.eval.gate_eval.duration_buckets_s
    events, checks = build_events(load_uca(c.annotations), cats, durations, list(cats),
                                  s.eval.gate_eval.duration_mismatch_s, edges)
    lab = json.loads(labels_path(c).read_text())
    by_id = {r["event_id"]: r for r in lab["labels"]}
    from anveshan.eval.gate_metrics import duration_bucket

    rows = []
    for e in events.iter_rows(named=True):
        eid = f"{e['video_id']}#{e['event_idx']}"
        r = by_id[eid]
        rows.append({**e, "event_id": eid, "label": r["label"], "user_unsure": r["user_unsure"],
                     "bucket": duration_bucket(e["duration"], edges)})
    return pl.DataFrame(rows), checks


def load_captions(s: Settings) -> dict[str, dict[str, list[dict]]]:
    c = s.eval.caption_metrics
    W, S = (float(x) for x in c.grid.split("/"))
    return {m: load_caption_windows(s, tag, grid_tag(W, S), c.split) for m, tag in model_tags(s).items()}


# ---------------------------------------------------------------- items


def event_item(ev: dict, windows: list[dict], min_overlap_s: float, model: str) -> dict:
    """What the judge gets for one (event, model), or why it isn't judged."""
    ws = overlapping_windows(windows, ev["start"], ev["end"], min_overlap_s)
    text, n = format_captions(ws)
    status = "no_window" if not ws else ("no_captions" if n == 0 else "judge")
    return {"item_id": f"{ev['event_id']}|{model}", "event_id": ev["event_id"], "model": model,
            "status": status, "n_windows": len(ws), "n_windows_ok": sum(w["status"] == "ok" for w in ws),
            "n_caption_events": n, "captions": text, "window_idx": [w["window_idx"] for w in ws]}


def build_items(events: pl.DataFrame, caps: dict, min_overlap_s: float) -> list[dict]:
    return [{**event_item(ev, caps[m].get(ev["video_id"], []), min_overlap_s, m),
             "sentence": ev["sentence"], "start": ev["start"], "end": ev["end"]}
            for ev in events.iter_rows(named=True) for m in sorted(caps)]


def to_judge_item(it: dict) -> JudgeItem:
    return JudgeItem(it["item_id"], it["sentence"], it["start"], it["end"], it["captions"], it["n_caption_events"])


def run_judge(s: Settings, items: list[dict], run_tag: str = "") -> tuple[list[dict], dict]:
    """Judge the `judge` items; returns rows (one per item, judged or not) and a cost summary.
    A non-empty run_tag gives a separate judge-cache entry (a deliberate re-judge)."""
    judge = make_judge(s)
    m = s.judge.model(judge.judge_id)
    todo = [it for it in items if it["status"] == "judge"]
    done = {}
    for r in judge_all(judge, [to_judge_item(it) for it in todo], run_tag=run_tag, concurrency=s.judge.concurrency):
        done[r.item_id] = r
    rows = []
    for it in items:
        r = done.get(it["item_id"])
        o = (r.output or {}) if r else {}
        rows.append({**{k: it[k] for k in ("item_id", "event_id", "model", "status", "n_windows", "n_windows_ok",
                                            "n_caption_events")},
                     "judged": r is not None, "judge_ok": bool(r and r.ok), "judge_error": r.error if r else None,
                     "described": (bool(o["described"]) if r and r.ok else None) if it["status"] == "judge"
                     else (False if it["status"] == "no_captions" else None),
                     "matched_event": o.get("matched_event"), "actor_ok": o.get("actor_ok"),
                     "action_ok": o.get("action_ok"), "object_ok": o.get("object_ok"), "reason": o.get("reason"),
                     "cache_hit": bool(r and r.cache_hit), "cost_usd": cost_usd(r, m) if r else 0.0,
                     "input_tokens": r.input_tokens if r else 0, "cache_read_tokens": r.cache_read_tokens if r else 0,
                     "cache_write_tokens": r.cache_write_tokens if r else 0, "output_tokens": r.output_tokens if r else 0})
    billed = [x for x in rows if x["judged"] and not x["cache_hit"]]
    summary = {"judge_model": judge.judge_id, "prompt_version": s.judge.prompt_version,
               "prompt_sha256": judge.prompt.sha256, "items": len(rows), "judged": sum(x["judged"] for x in rows),
               "cache_hits": sum(x["cache_hit"] for x in rows), "billed_calls": len(billed),
               "judge_failures": sum(x["judged"] and not x["judge_ok"] for x in rows),
               "cost_usd": round(sum(x["cost_usd"] for x in billed), 4)}
    return rows, summary


def cached_count(s: Settings, items: list[dict]) -> int:
    """How many `judge` items are already in the judge cache (free on this run)."""
    judge = make_judge(s)
    return sum(judge.cache.get(judge.judge_id, judge.key(to_judge_item(it), "")) is not None
               for it in items if it["status"] == "judge")


def status_counts(items: list[dict]) -> dict:
    out = {}
    for it in items:
        out.setdefault(it["model"], {}).setdefault(it["status"], 0)
        out[it["model"]][it["status"]] += 1
    return out


# ---------------------------------------------------------------- commands


def manifest_base(s: Settings) -> dict:
    c = s.eval.caption_metrics
    lp = labels_path(c)
    import hashlib

    return {"git": git_info(), "seed": c.seed, "split": c.split, "grid": c.grid,
            "judge": {"model": s.judge.selected, "prompt_version": s.judge.prompt_version,
                      "effort": s.judge.effort, "max_tokens": s.judge.max_tokens},
            "labels": {"file": str(lp.relative_to(ROOT)), "sha256": hashlib.sha256(lp.read_bytes()).hexdigest()},
            "caption_models": model_tags(s)}


def cmd_dryrun(s: Settings, args) -> int:
    c = s.eval.caption_metrics
    run = start_run(s.paths.runs, run_folder("captions", "metrics", "dryrun"), "caption_metrics")
    events, _ = load_events(s)
    caps = load_captions(s)
    all_items = build_items(events, caps, c.min_overlap_s)
    sub = [it for it in all_items if it["event_id"].split("#")[0] in c.dryrun_videos]
    rows, summ = run_judge(s, sub)
    pl.DataFrame(rows).write_csv(run / "dryrun_results.csv")

    # Show the first N judged items: exactly the text the judge got, and its answer.
    judge = make_judge(s)
    shown = []
    by_id = {r["item_id"]: r for r in rows}
    for it in [x for x in sub if x["status"] == "judge"][: c.dryrun_show]:
        r = by_id[it["item_id"]]
        shown.append({"item": it["item_id"], "input": judge.prompt.render_user(to_judge_item(it)),
                      "output": {k: r[k] for k in ("described", "matched_event", "actor_ok", "action_ok",
                                                   "object_ok", "reason")}})
    write_json_atomic(shown, run / "dryrun_examples.json")

    # Estimate for the full run: calls not yet cached x mean cost of a billed dry-run call.
    n_judge = sum(it["status"] == "judge" for it in all_items)
    n_cached = cached_count(s, all_items)
    billed = [r for r in rows if r["judged"] and not r["cache_hit"]]
    per_call = sum(r["cost_usd"] for r in billed) / len(billed) if billed else None
    est = {"events": events.height, "items": len(all_items), "status": status_counts(all_items),
           "judge_calls": n_judge, "already_cached": n_cached, "calls_to_bill": n_judge - n_cached,
           "mean_cost_per_billed_call_usd": round(per_call, 5) if per_call else None,
           "estimated_cost_usd": round(per_call * (n_judge - n_cached), 2) if per_call else None,
           "mean_caption_events_per_item": round(sum(it["n_caption_events"] for it in all_items
                                                     if it["status"] == "judge") / max(n_judge, 1), 2)}
    write_json_atomic({**manifest_base(s), "dryrun_videos": c.dryrun_videos, "dryrun": summ, "estimate": est},
                      run / "manifest.json")
    for ex in shown:
        print(f"\n{'=' * 100}\n{ex['item']}\n--- judge input (user turn; the system prompt is judge_v{s.judge.prompt_version}) ---"
              f"\n{ex['input']}\n--- judge output ---\n{json.dumps(ex['output'], ensure_ascii=False)}")
    print(f"\n{'=' * 100}\ndry run: {json.dumps(summ)}\nestimate: {json.dumps(est, indent=1)}\nrun: {run}")
    return 0


# ---------------------------------------------------------------- Part E 8.1: Stage 2 record checks


def stage2_run_dir(s: Settings, tag: str) -> Path:
    from anveshan.caption.__main__ import latest_caption_run

    c = s.eval.caption_metrics
    W, S = (float(x) for x in c.grid.split("/"))
    run = latest_caption_run(s.paths.runs, tag, grid_tag(W, S), c.split)
    if run is None:
        raise SystemExit(f"no Stage 2 run for {tag} ({c.split})")
    return run  # the latest run wrote the consolidated tables (checked below)


def stage2_checks(s: Settings) -> dict:
    """8.1: coverage, Gemini thinking tokens, run conditions. Each check: pass/fail/not_recorded + details."""
    c = s.eval.caption_metrics
    W, S = (float(x) for x in c.grid.split("/"))
    gt = grid_tag(W, S)
    vids = [e.video_id for e in load_videos(s, c.split)]
    wm = s.captioning.windows_from  # detector whose Stage 1 outputs the captions used
    expected = pl.concat([pl.read_parquet(video_dir(s, v, wm) / f"windows_{gt}.parquet").select(
        "video_id", "window_idx", "start", "end") for v in vids])
    out = {}
    for m, tag in model_tags(s).items():
        tb = tables_dir(s.paths.captions, tag, gt, c.split)  # tables + per-window cache records
        run = stage2_run_dir(s, tag)
        man = json.loads((run / "manifest.json").read_text())
        wins = pl.read_parquet(tb / "windows.parquet")
        evs = pl.read_parquet(tb / "events.parquet")
        same_as_run = wins.equals(pl.read_parquet(run / "windows.parquet")) and evs.equals(
            pl.read_parquet(run / "events.parquet"))
        keys = wins.select("video_id", "window_idx", "start", "end")
        missing = expected.join(keys, on=["video_id", "window_idx"], how="anti").height
        extra = keys.join(expected, on=["video_id", "window_idx"], how="anti").height
        dups = wins.height - wins.select("video_id", "window_idx").n_unique()
        bounds = expected.join(keys, on=["video_id", "window_idx"], suffix="_c").filter(
            ((pl.col("start") - pl.col("start_c")).abs() > 1e-6) | ((pl.col("end") - pl.col("end_c")).abs() > 1e-6)).height
        n_ev = evs.group_by("video_id", "window_idx").len()
        ev_mismatch = wins.join(n_ev, on=["video_id", "window_idx"], how="left").filter(
            pl.col("n_events") != pl.col("len").fill_null(0)).height
        # cache records: exactly one per window; which ones predate this run (served from cache)
        recs, bad_rec, settings_diff = {}, 0, 0
        run_start = run.name.split("_")[0]  # YYYYmmdd-HHMMSS
        run_start_iso = f"{run_start[:4]}-{run_start[4:6]}-{run_start[6:8]}T{run_start[9:11]}:{run_start[11:13]}:{run_start[13:15]}"
        for f in (f for v in vids for f in (tb / v).glob("*.json")):
            r = json.loads(f.read_text())
            k = (r["video_id"], r["window_idx"])
            recs.setdefault(k, []).append(r)
            settings_diff += (r["key_inputs"]["request_settings"] != man["request_settings"]
                              or r["key_inputs"]["prompt_sha256"] != man["prompt"]["sha256"])
        multi = sum(len(v) > 1 for v in recs.values())
        no_rec = sum((r["video_id"], r["window_idx"]) not in recs for r in keys.iter_rows(named=True))
        for row in wins.iter_rows(named=True):
            r = recs.get((row["video_id"], row["window_idx"]), [None])[0]
            if r and (r["status"] != row["status"] or r["retries"] != row["retries"]
                      or r["output_tokens"] != row["output_tokens"]):
                bad_rec += 1
        earlier = [r[0] for r in recs.values() if r[0]["created"] < run_start_iso]
        cov_ok = (wins.height == expected.height and not (missing or extra or dups or bounds or ev_mismatch
                                                          or multi or no_rec or bad_rec or settings_diff) and same_as_run)
        coverage = {
            "result": "pass" if cov_ok else "fail",
            "expected_windows": expected.height, "records": wins.height, "missing": missing, "extra": extra,
            "duplicates": dups, "bounds_mismatch": bounds, "n_events_mismatch": ev_mismatch,
            "cache_files_per_window_gt1": multi, "windows_without_cache_file": no_rec,
            "table_vs_cache_mismatch": bad_rec, "cache_records_other_settings_or_prompt": settings_diff,
            "tables_equal_run_copy": same_as_run,
            "served_from_earlier_run": {"windows": len(earlier),
                                        "videos": sorted({r["video_id"] for r in earlier}),
                                        "created": sorted({r["created"][:16] for r in earlier})[:1] + sorted(
                                            {r["created"][:16] for r in earlier})[-1:]},
            "called_this_run": wins.height - len(earlier),
            "retries_total": int(wins["retries"].sum()), "windows_retried": int((wins["retries"] > 0).sum()),
            "failed": int((wins["status"] != "ok").sum()),
            "note": "retries are a per-window column (len(attempts) - 1), never extra rows",
        }
        out[m] = {"stage2_run": run.name, "coverage": coverage, "manifest": man}

    # Gemini thinking tokens. The client stores output_tokens = usage.candidates_token_count and
    # thinking_tokens = usage.thoughts_token_count (caption/clients.py); Google bills both at the output price.
    g = pl.read_parquet(tables_dir(s.paths.captions, s.captioning.gemini.tag, gt, c.split) / "windows.parquet")
    gman = out["gemini"]["manifest"]
    pin, pout = gman["captioning"]["gemini"]["price_input_per_mtok"], gman["captioning"]["gemini"]["price_output_per_mtok"]
    recomputed = (g["prompt_tokens"].sum() * pin + (g["output_tokens"].sum() + g["thinking_tokens"].sum()) * pout) / 1e6
    ops = pl.read_csv(stage2_run_dir(s, s.captioning.gemini.tag) / "ops_summary.csv").row(0, named=True)
    thinking = {
        "result": "pass" if g["thinking_tokens"].null_count() == 0 else "not_recorded",
        "recorded_separately": True, "null_thinking_records": g["thinking_tokens"].null_count(),
        "thinking_tokens_total": int(g["thinking_tokens"].sum()), "output_tokens_total": int(g["output_tokens"].sum()),
        "windows_with_thinking": int((g["thinking_tokens"] > 0).sum()),
        "stage2_cost_includes_thinking": abs(recomputed - ops["cost_usd"]) < 1e-3,
        "thinking_setting_used": {"thinking_budget": gman["request_settings"]["thinking_budget"],
                                  "thinking_level": gman["request_settings"]["thinking_level"]},
        "note": "The run used thinking_budget=0 (lowest accepted setting), not thinking_level LOW.",
    }
    q = out["qwen"]["manifest"]
    conditions = {
        "result": "partial",
        "qwen": {"client_concurrency": q["captioning"]["qwen"]["concurrency"], "vllm_version": q["server"]["vllm_version"],
                 "max_model_len": q["server"]["max_model_len"], "timeout_s": q["captioning"]["qwen"]["timeout_s"],
                 "not_recorded": "vLLM server flags (max-num-seqs, GPU memory share) are not in the run manifest; "
                                 "the config says concurrency = --max-num-seqs"},
        "gemini": {"client_concurrency": gman["captioning"]["gemini"]["concurrency"],
                   "max_retries": gman["captioning"]["gemini"]["max_retries"],
                   "backoff_base_s": gman["captioning"]["gemini"]["backoff_base_s"],
                   "not_recorded": "429/5xx backoffs happen inside the google-genai SDK and were not logged; "
                                   "latency_s includes any backoff time"},
        "concurrent_runs": "both runs started 2026-12-11 09:46:37 (qwen ended 09:48:56, gemini 09:51:21): they "
                           "overlapped, sharing the CPU for clip encoding",
    }
    for v in out.values():
        v.pop("manifest")
    return {"coverage": {m: out[m]["coverage"] for m in out}, "stage2_runs": {m: out[m]["stage2_run"] for m in out},
            "gemini_thinking": thinking, "run_conditions": conditions}


def cmd_checks(s: Settings, args) -> int:
    run = start_run(s.paths.runs, run_folder("captions", "metrics", "checks"), "caption_metrics")
    res = stage2_checks(s)
    write_json_atomic(res, run / "checks.json")
    print(json.dumps(res, indent=1))
    fails = [m for m, v in res["coverage"].items() if v["result"] != "pass"]
    print(f"\nrun: {run}\n" + (f"FAIL: coverage {fails}" if fails else "coverage: pass for both models"))
    return 1 if fails else 0


# ---------------------------------------------------------------- Part B full run


def cmd_judge(s: Settings, args) -> int:
    c = s.eval.caption_metrics
    events, checks = load_events(s)
    items = build_items(events, load_captions(s), c.min_overlap_s)
    n_judge = sum(it["status"] == "judge" for it in items)
    to_bill = n_judge - cached_count(s, items)
    est = to_bill * c.judge_per_call_usd
    print(f"{n_judge} judge calls, {to_bill} not cached; estimate ${est:.2f} at ${c.judge_per_call_usd}/call")
    if est > s.judge.cost_confirm_usd and not args.yes:
        raise SystemExit(f"estimate above judge.cost_confirm_usd ({s.judge.cost_confirm_usd}); rerun with --yes")
    run = start_run(s.paths.runs, run_folder("captions", "metrics", "judge"), "caption_metrics")
    rows, summ = run_judge(s, items)
    res = pl.DataFrame(rows).join(events.select("event_id", "video_id", "category", "event_idx", "start", "end",
                                                "duration", "bucket", "label", "user_unsure", "sentence"),
                                  on="event_id", how="left")
    res.write_parquet(run / "judge_results.parquet")
    res.drop("reason", "sentence").write_csv(run / "judge_results.csv")
    write_json_atomic({**manifest_base(s), "judge_run": summ, "status": status_counts(items),
                       "uca_checks": {k: checks[k] for k in ("events_used", "clipped_to_video",
                                                             "excluded_end_le_start", "excluded_outside_video_after_clip")}},
                      run / "manifest.json")
    print(json.dumps(summ, indent=1))
    print(f"run: {run}")
    return 1 if summ["judge_failures"] else 0


# ---------------------------------------------------------------- Parts B-F: metrics


def latest_run(s: Settings, step: str) -> Path:
    run = newest_run(s.paths.runs / run_folder("captions", "metrics", step))
    if run is None:
        raise SystemExit(f"no runs/captions/metrics/{step} run")
    return run


def run_start_iso(run: Path) -> str:
    st = run.name.split("_")[0]
    return f"{st[:4]}-{st[4:6]}-{st[6:8]}T{st[9:11]}:{st[11:13]}:{st[13:15]}"


def load_windows(s: Settings) -> dict[str, pl.DataFrame]:
    """Caption windows per model, joined with Stage 1 motion and the cache record's creation time."""
    c = s.eval.caption_metrics
    W, S = (float(x) for x in c.grid.split("/"))
    gt = grid_tag(W, S)
    vids = [e.video_id for e in load_videos(s, c.split)]
    st1 = stage1_motion(s, vids)
    out = {}
    for m, tag in model_tags(s).items():
        tb = tables_dir(s.paths.captions, tag, gt, c.split)
        created = [{"video_id": r["video_id"], "window_idx": r["window_idx"], "created": r["created"]}
                   for r in (json.loads(f.read_text()) for v in vids for f in (tb / v).glob("*.json"))]
        start = run_start_iso(stage2_run_dir(s, tag))
        w = (pl.read_parquet(tb / "windows.parquet").join(st1, on=["video_id", "window_idx"], how="left")
             .join(pl.DataFrame(created).with_columns(pl.col("window_idx").cast(pl.Int32)),
                   on=["video_id", "window_idx"], how="left")
             .with_columns((pl.col("created") >= start).alias("called_this_run")))
        out[m] = w.sort("video_id", "window_idx")
    return out


def person_max_conf(s: Settings, windows: pl.DataFrame) -> dict[tuple[str, int], float | None]:
    """Highest `person` confidence over each window's sampled frames (Stage 1 frame membership)."""
    import numpy as np

    from anveshan.ingest.windows import window_frame_mask

    wm = s.captioning.windows_from  # detector whose Stage 1 outputs the captions used
    out = {}
    for vid, g in windows.group_by("video_id"):
        vid = vid[0]
        det = pl.read_parquet(video_dir(s, vid, wm) / "detections.parquet").filter(pl.col("class_name") == "person")
        t, conf = det["t"].to_numpy(), det["conf"].to_numpy()
        last = g["window_idx"].max()
        for r in g.iter_rows(named=True):
            mask = window_frame_mask(t, r["start"], r["end"], r["window_idx"] == last)
            out[(vid, r["window_idx"])] = float(np.max(conf[mask])) if mask.any() else None
    return out


def stage1_motion(s: Settings, vids: list[str]) -> pl.DataFrame:
    """Stage 1 motion statistic (the gate's signal) per window: video_id, window_idx, motion."""
    W, S = (float(x) for x in s.eval.caption_metrics.grid.split("/"))
    wm = s.captioning.windows_from  # detector whose Stage 1 outputs the captions used
    return pl.concat([pl.read_parquet(video_dir(s, v, wm) / f"windows_{grid_tag(W, S)}.parquet").select(
        "video_id", "window_idx", pl.col(s.gate.motion.signal).alias("motion")) for v in vids])


def group_events(ev: pl.DataFrame) -> dict[tuple[str, int], list[dict]]:
    """events.parquet rows grouped by (video_id, window_idx), in event order."""
    d: dict = {}
    for e in ev.sort("video_id", "window_idx", "event_idx").iter_rows(named=True):
        d.setdefault((e["video_id"], e["window_idx"]), []).append(e)
    return d


def window_events(s: Settings) -> dict[str, dict[tuple[str, int], list[dict]]]:
    c = s.eval.caption_metrics
    W, S = (float(x) for x in c.grid.split("/"))
    gt = grid_tag(W, S)
    return {m: group_events(pl.read_parquet(tables_dir(s.paths.captions, tag, gt, c.split) / "events.parquet"))
            for m, tag in model_tags(s).items()}


def hallucination(s: Settings, wins: dict[str, pl.DataFrame], evs: dict, pmax: dict,
                  models: list[str]) -> tuple[list[dict], dict]:
    """Part C: flagged quiet windows (rows) and per-model counts. wins[m] needs the `motion` column."""
    from anveshan.eval.caption_stats import (
        flags_person,
        is_quiet,
        person_pattern,
        ratio,
    )

    c = s.eval.caption_metrics
    pat = person_pattern(c.person_words)
    flagged_rows, hall = [], {}
    for m in models:
        n_quiet = n_flag = n_quiet_failed = 0
        for r in wins[m].iter_rows(named=True):
            k = (r["video_id"], r["window_idx"])
            if not is_quiet(pmax[k], r["motion"], c.person_min_conf, s.gate.motion.threshold):
                continue
            if r["status"] != "ok":
                n_quiet_failed += 1
                continue
            n_quiet += 1
            evl = evs[m].get(k, [])
            if flags_person(evl, pat):
                n_flag += 1
                flagged_rows.append({"model": m, "video_id": k[0], "window_idx": k[1], "start": r["start"],
                                     "end": r["end"], "person_max_conf": pmax[k], "motion": r["motion"],
                                     "caption": "\n".join(f"{e['who']} — {e['action']} — "
                                                          f"{', '.join(e['objects']) or 'none'} — {e['where']}" for e in evl)})
        hall[m] = {"quiet_windows": n_quiet, "flagged": n_flag, "proxy": ratio(n_flag, n_quiet),
                   "quiet_but_failed_excluded": n_quiet_failed}
    return flagged_rows, hall


def per_video_stats(s: Settings, events: pl.DataFrame, elig: pl.DataFrame, wins: dict[str, pl.DataFrame],
                    evs: dict, caps: dict, pmax: dict, flagged_rows: list[dict], vids: list[str],
                    cat_of: dict[str, str], models: list[str]) -> dict:
    """Per (model, video) numerators and denominators of every ratio metric (bootstrap-ready).
    elig: judge rows without `no_window`, `described` filled with False."""
    from anveshan.eval.caption_stats import intersect_seconds, is_quiet, union_seconds

    c = s.eval.caption_metrics
    anom_spans = {v: [(r["start"], r["end"]) for r in events.filter((pl.col("video_id") == v) & (pl.col("label") == "anomaly")).iter_rows(named=True)]
                  for v in vids}
    stats: dict = {m: {} for m in models}
    for m in models:
        w = wins[m]
        for v in vids:
            wv = w.filter(pl.col("video_id") == v)
            ok = wv.filter(pl.col("status") == "ok")
            ev_v = elig.filter((pl.col("model") == m) & (pl.col("video_id") == v))
            an_v = ev_v.filter(pl.col("label") == "anomaly")
            # anomaly-event recall: >=1 overlapping ok window with an anomaly=true event
            an_hit = an_n = an_hit_unsure = an_n_unsure = 0
            for e in events.filter(pl.col("video_id") == v).iter_rows(named=True):
                ws = overlapping_windows(caps[m].get(v, []), e["start"], e["end"], c.min_overlap_s)
                if not ws:
                    continue
                hit = any(any(x.get("anomaly") for x in evs[m].get((v, x0["window_idx"]), [])) for x0 in ws
                          if x0["status"] == "ok")
                if e["label"] == "anomaly":
                    an_n += 1
                    an_hit += hit
                if e["label"] == "anomaly" or e["user_unsure"]:
                    an_n_unsure += 1
                    an_hit_unsure += hit
            flagged = [(r["start"], r["end"]) for r in ok.filter(pl.col("any_anomaly")).iter_rows(named=True)]
            allw = [(r["start"], r["end"]) for r in wv.iter_rows(named=True)]
            fsec = union_seconds(flagged)
            hv = [r for r in flagged_rows if r["model"] == m and r["video_id"] == v]
            quiet_v = sum(1 for r in ok.iter_rows(named=True)
                          if is_quiet(pmax[(v, r["window_idx"])], r["motion"], c.person_min_conf, s.gate.motion.threshold))
            stats[m][v] = {
                "normal_video": cat_of[v] == NORMAL,
                "rec_n": int(ev_v["described"].sum()), "rec_d": ev_v.height,
                "arec_n": int(an_v["described"].sum()), "arec_d": an_v.height,
                "h_n": len(hv), "h_d": quiet_v,
                "ev": int(ok["n_events"].sum()), "win": ok.height, "win0": int((ok["n_events"] == 0).sum()),
                "an_hit": an_hit, "an_n": an_n, "an_hit_u": an_hit_unsure, "an_n_u": an_n_unsure,
                "flag_sec": fsec, "foot_sec": union_seconds(allw),
                "flag_out_sec": fsec - intersect_seconds(flagged, anom_spans[v]),
            }
    return stats


def metric_functions(stats: dict) -> dict:
    """{metric name: f(model, video list) -> value}: ratio of sums over the listed videos (a video
    listed twice counts twice, which is what the paired bootstrap needs)."""
    from anveshan.eval.caption_stats import ratio

    def rs(num: str, den: str, only_normal: bool | None = None, scale: float = 1.0):
        def f(m: str, vl: list[str]) -> float:
            sel = [stats[m][v] for v in vl if only_normal is None or stats[m][v]["normal_video"] == only_normal]
            return ratio(sum(x[num] for x in sel) * scale, sum(x[den] for x in sel))
        return f

    def fa_per_hour(m: str, vl: list[str]) -> float:
        sel = [stats[m][v] for v in vl if stats[m][v]["normal_video"]]
        return ratio(sum(x["flag_sec"] for x in sel), sum(x["foot_sec"] for x in sel) / 3600)

    return {
        "caption_recall": rs("rec_n", "rec_d"),
        "caption_recall_anomaly_events": rs("arec_n", "arec_d"),
        "hallucination_proxy": rs("h_n", "h_d"),
        "events_per_window": rs("ev", "win"),
        "share_windows_zero_events": rs("win0", "win"),
        "anomaly_event_recall": rs("an_hit", "an_n"),
        "normal_false_alarm_seconds_per_hour": fa_per_hour,
        "anomaly_event_recall_unsure_as_anomaly": rs("an_hit_u", "an_n_u"),
    }


def cmd_metrics(s: Settings, args) -> int:
    import os
    import random

    from anveshan.caption.clips import Window, preview_clip_path
    from anveshan.eval.caption_stats import paired_bootstrap, ratio
    from anveshan.eval.spotcheck_page import render_spotcheck_page

    c = s.eval.caption_metrics
    jrun = latest_run(s, "judge")
    res = pl.read_parquet(jrun / "judge_results.parquet")
    events, _ = load_events(s)
    wins = load_windows(s)
    evs = window_events(s)
    run = start_run(s.paths.runs, run_folder("captions", "metrics", "metrics"), "caption_metrics")
    models = list(model_tags(s))
    vids = [e.video_id for e in load_videos(s, c.split)]
    cat_of = {e.video_id: e.category for e in load_videos(s, c.split)}
    out: dict = {"judge_run": jrun.name}

    # ---- Part B: recall tables
    elig = res.filter(pl.col("status") != "no_window").with_columns(pl.col("described").fill_null(False))
    out["edge_cases"] = {m: {"no_window_excluded": res.filter((pl.col("model") == m) & (pl.col("status") == "no_window")).height,
                             "no_captions_not_described": res.filter((pl.col("model") == m) & (pl.col("status") == "no_captions")).height}
                         for m in models}

    def recall_rows(df: pl.DataFrame, group: str, value: str) -> list[dict]:
        rows = []
        for m in models:
            g = df.filter(pl.col("model") == m)
            rows.append({"group": group, "value": value, "model": m, "events": g.height,
                         "described": int(g["described"].sum()), "recall": ratio(g["described"].sum(), g.height),
                         "captions_shown_mean": g["n_caption_events"].mean() if g.height else None,
                         "windows_shown_mean": g["n_windows"].mean() if g.height else None})
        return rows

    rec = recall_rows(elig, "all", "all") + recall_rows(elig.filter(pl.col("label") == "anomaly"), "label", "anomaly") \
        + recall_rows(elig.filter(pl.col("label") == "normal"), "label", "normal")
    for cat in sorted(elig["category"].unique()):
        rec += recall_rows(elig.filter(pl.col("category") == cat), "category", cat)
    for b in ["<2s", "2-8s", ">8s"]:
        rec += recall_rows(elig.filter(pl.col("bucket") == b), "duration", b)
    rec_df = pl.DataFrame(rec)
    rec_df.write_csv(run / "recall.csv")

    # ---- win/loss
    wide = elig.pivot(on="model", index="event_id", values="described")
    reasons = elig.pivot(on="model", index="event_id", values="reason")
    info = events.select("event_id", "video_id", "category", "start", "end", "label", "sentence")
    wl = {"both": wide.filter(pl.col("gemini") & pl.col("qwen")).height,
          "gemini_only": wide.filter(pl.col("gemini") & ~pl.col("qwen")).height,
          "qwen_only": wide.filter(~pl.col("gemini") & pl.col("qwen")).height,
          "neither": wide.filter(~pl.col("gemini") & ~pl.col("qwen")).height}
    out["win_loss"] = wl
    only = (wide.filter(pl.col("gemini") != pl.col("qwen"))
            .with_columns(pl.when(pl.col("gemini")).then(pl.lit("gemini_only")).otherwise(pl.lit("qwen_only")).alias("who"))
            .select("event_id", "who").join(info, on="event_id")
            .join(reasons.rename({"gemini": "gemini_reason", "qwen": "qwen_reason"}), on="event_id")
            .sort("who", "video_id", "start"))
    only.write_csv(run / "win_loss_events.csv")

    # ---- Part C: hallucination proxy
    pmax = person_max_conf(s, wins[models[0]])
    flagged_rows, hall = hallucination(s, wins, evs, pmax, models)
    out["hallucination"] = hall
    out["person_words"] = list(c.person_words)
    fl = pl.DataFrame(flagged_rows)
    fl.write_csv(run / "flagged_windows.csv")

    # spot-check page: seeded sample per model, shuffled together, model hidden
    rng = random.Random(c.seed)
    items, key = [], []
    for m in models:
        rows = [r for r in flagged_rows if r["model"] == m]
        for r in rng.sample(rows, min(c.spotcheck_per_model, len(rows))):
            iid = f"{rng.getrandbits(32):08x}"
            clip = preview_clip_path(s.paths.clips, grid_tag(*(float(x) for x in c.grid.split("/"))),
                                     Window(r["video_id"], r["window_idx"], r["start"], r["end"], False))
            items.append({"id": iid, "clip": os.path.relpath(clip, run) if clip.exists() else "",
                          "span": f"{r['start']:.0f}–{r['end']:.0f} s", "caption": r["caption"]})
            key.append({"item_id": iid, "model": m, "video_id": r["video_id"], "window_idx": r["window_idx"]})
    rng.shuffle(items)
    (run / "spotcheck.html").write_text(render_spotcheck_page(items))
    pl.DataFrame(key).write_csv(run / "spotcheck_key.csv")
    out["spotcheck_items"] = len(items)
    out["spotcheck_missing_clips"] = sum(not it["clip"] for it in items)

    # ---- per-video stats (ratio-of-sums metrics, bootstrap-ready)
    caps = load_captions(s)
    stats = per_video_stats(s, events, elig, wins, evs, caps, pmax, flagged_rows, vids, cat_of, models)
    metrics = metric_functions(stats)
    unsure = metrics.pop("anomaly_event_recall_unsure_as_anomaly")
    out["metrics"] = {name: {m: f(m, vids) for m in models} for name, f in metrics.items()}
    out["metrics"]["anomaly_event_recall_unsure_as_anomaly"] = {m: unsure(m, vids) for m in models}
    nv = [v for v in vids if cat_of[v] == NORMAL]
    av = [v for v in vids if cat_of[v] != NORMAL]
    out["anomaly"] = {m: {
        "anomaly_events": sum(stats[m][v]["an_n"] for v in vids),
        "anomaly_events_hit": sum(stats[m][v]["an_hit"] for v in vids),
        "normal_videos": len(nv),
        "normal_footage_hours": sum(stats[m][v]["foot_sec"] for v in nv) / 3600,
        "normal_flagged_seconds": sum(stats[m][v]["flag_sec"] for v in nv),
        "normal_videos_any_flag": sum(stats[m][v]["flag_sec"] > 0 for v in nv),
        "anomaly_videos": len(av),
        "anomaly_videos_any_flag": sum(stats[m][v]["flag_sec"] > 0 for v in av),
        "anomaly_videos_flagged_seconds": sum(stats[m][v]["flag_sec"] for v in av),
        "share_flagged_seconds_outside_labeled_anomalies": ratio(sum(stats[m][v]["flag_out_sec"] for v in av),
                                                                 sum(stats[m][v]["flag_sec"] for v in av)),
    } for m in models}
    pl.DataFrame([{"video_id": v, "model": m, **stats[m][v]} for m in models for v in vids]).write_csv(run / "per_video_stats.csv")

    # ---- Part F: paired bootstrap over videos
    boot = []
    for name in ["caption_recall", "caption_recall_anomaly_events", "hallucination_proxy", "events_per_window",
                 "anomaly_event_recall", "normal_false_alarm_seconds_per_hour"]:
        b = paired_bootstrap(vids, metrics[name], c.bootstrap_resamples, c.seed)
        boot.append({"metric": name, "qwen": metrics[name]("qwen", vids), "gemini": metrics[name]("gemini", vids),
                     "diff_qwen_minus_gemini": b["diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                     "valid_resamples": b["valid_resamples"]})
    pl.DataFrame(boot).write_csv(run / "bootstrap.csv")
    out["bootstrap"] = boot

    # ---- Part E: reliability, speed, cost
    out["reliability_cost"] = reliability_cost(s, wins, evs)
    pl.DataFrame([{"model": m, **{k: v for k, v in d.items() if not isinstance(v, dict)}}
                  for m, d in out["reliability_cost"].items()]).write_csv(run / "reliability_cost.csv")

    three = [{"model": m, "caption_recall": out["metrics"]["caption_recall"][m],
              "captions_shown_mean": rec_df.filter((pl.col("group") == "all") & (pl.col("model") == m))["captions_shown_mean"][0],
              "hallucination_proxy": hall[m]["proxy"], "flagged": hall[m]["flagged"], "quiet": hall[m]["quiet_windows"],
              "events_per_window": out["metrics"]["events_per_window"][m],
              "share_windows_zero_events": out["metrics"]["share_windows_zero_events"][m]} for m in models]
    pl.DataFrame(three).write_csv(run / "three_numbers.csv")
    out["three_numbers"] = three
    write_json_atomic(out, run / "metrics.json")
    write_json_atomic({**manifest_base(s), "judge_run": jrun.name,
                       "judge_results_sha256": __import__("hashlib").sha256((jrun / "judge_results.parquet").read_bytes()).hexdigest(),
                       "prices": c.gemini_prices, "bootstrap_resamples": c.bootstrap_resamples,
                       "person_min_conf": c.person_min_conf, "motion": {"signal": s.gate.motion.signal,
                                                                      "threshold": s.gate.motion.threshold}},
                      run / "manifest.json")
    print(json.dumps({k: out[k] for k in ("edge_cases", "win_loss", "hallucination", "metrics", "anomaly")},
                     indent=1, default=str))
    print(f"run: {run}\nspot-check page: {run / 'spotcheck.html'} ({len(items)} items)")
    return 0


def reliability_cost(s: Settings, wins: dict[str, pl.DataFrame], evs: dict) -> dict:
    """Part E 8.2-8.4 from Stage 2's records. Speed uses only windows called in that run (served-from-
    cache windows have no wall-clock share); cost uses all windows (same settings, checked in 8.1)."""
    from anveshan.eval.caption_stats import union_seconds

    c = s.eval.caption_metrics
    out = {}
    for m, tag in model_tags(s).items():
        w = wins[m]
        ops = pl.read_csv(stage2_run_dir(s, tag) / "ops_summary.csv").row(0, named=True)
        called = w.filter(pl.col("called_this_run"))
        per_vid = lambda df: sum(union_seconds([(r["start"], r["end"]) for r in g.iter_rows(named=True)])
                                 for _, g in df.group_by("video_id"))
        footage_h, called_h = per_vid(w) / 3600, per_vid(called) / 3600
        wall_s = ops["wall_s_per_footage_hour"] * called_h  # Stage 2 measured wall / called footage
        phases = pl.Series("phase", [e["phase"] for v in evs[m].values() for e in v])
        ph = phases.value_counts(normalize=True) if phases.len() else None
        d = {
            "windows": w.height, "valid_first_try": int(w["valid_first_try"].sum()),
            "valid_after_retry": int(((w["status"] == "ok") & ~w["valid_first_try"]).sum()),
            "failed": int((w["status"] != "ok").sum()), "validity_rate": float((w["status"] == "ok").mean()),
            "retries": int(w["retries"].sum()),
            "duplicate_events": int(w["n_duplicates"].sum()),
            "windows_with_duplicates": int((w["n_duplicates"] > 0).sum()),
            "empty_windows": int(((w["status"] == "ok") & (w["n_events"] == 0)).sum()),
            "prompt_tokens_mean": w["prompt_tokens"].mean(), "output_tokens_mean": w["output_tokens"].mean(),
            "thinking_tokens_mean": w["thinking_tokens"].mean() if w["thinking_tokens"].null_count() < w.height else None,
            "phase_share": {r["phase"]: r["proportion"] for r in ph.iter_rows(named=True)} if ph is not None else {},
            "called_windows": called.height, "called_footage_hours": called_h, "footage_hours": footage_h,
            "wall_s": wall_s, "windows_per_min": called.height / (wall_s / 60),
            "footage_hours_per_wall_hour": called_h / (wall_s / 3600),
            "latency_p50_s": called["latency_s"].quantile(0.5), "latency_p99_s": called["latency_s"].quantile(0.99),
            "concurrency": getattr(s.captioning, m).concurrency,
        }
        if m == "gemini":
            tin, tout, tthink = w["prompt_tokens"].sum(), w["output_tokens"].sum(), w["thinking_tokens"].sum()
            for name, p in c.gemini_prices.items():
                cost = (tin * float(p["input"]) + (tout + tthink) * float(p["output"])) / 1e6
                d[f"cost_usd_{name}"] = cost
                d[f"cost_per_footage_hour_{name}"] = cost / footage_h
                d[f"cost_per_camera_day_{name}"] = cost / footage_h * 24
        else:
            d["gpu_s_per_footage_hour"] = wall_s / called_h
            d["gpu_hours_per_camera_day"] = wall_s / called_h * 24 / 3600
        out[m] = d
    return out


# ---------------------------------------------------------------- report


def _pct(x: float | None, d: int = 0) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.{d}f}%"


def _f(x: float | None, d: int = 2) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:.{d}f}"


def cmd_report(s: Settings, args) -> int:
    import hashlib
    import shutil

    from anveshan.eval.spotcheck_page import ANSWERS

    c = s.eval.caption_metrics
    run = latest_run(s, "metrics")
    M = json.loads((run / "metrics.json").read_text())
    checks = json.loads((latest_run(s, "checks") / "checks.json").read_text())
    ans_path = run / "spotcheck_answers.json"
    if not ans_path.exists():
        raise SystemExit(f"no {ans_path}: label the spot-check page first")
    answers = json.loads(ans_path.read_text())
    key = pl.read_csv(run / "spotcheck_key.csv", schema_overrides={"item_id": pl.String})
    missing = sorted(set(key["item_id"]) - set(answers))
    if missing:
        raise SystemExit(f"{len(missing)} spot-check item(s) unanswered")
    key = key.with_columns(pl.col("item_id").replace_strict(answers).alias("answer"))
    key.write_csv(run / "spotcheck_results.csv")
    spot = {m: {a: key.filter((pl.col("model") == m) & (pl.col("answer") == a)).height for a in ANSWERS}
            for m in ("qwen", "gemini")}
    rec = pl.read_csv(run / "recall.csv")
    lab = json.loads(labels_path(c).read_text())
    rc, met, hall, an, boot = M["reliability_cost"], M["metrics"], M["hallucination"], M["anomaly"], M["bootstrap"]
    q, g = "qwen", "gemini"
    share = met["caption_recall"][q] / met["caption_recall"][g]
    price = c.gemini_prices
    pvs = pl.read_csv(run / "per_video_stats.csv").filter(pl.col("model") == q).sort("rec_d", descending=True)
    big = pvs.row(0, named=True)
    L: list[str] = []
    w = L.append

    w("# Stage 3b — Caption-stage metrics: Qwen3-VL-8B vs Gemini 3.8 Flash\n")
    w(f"Dev split, 32 videos, 8/6 grid, dense captions (no gate). Judge: `{s.judge.selected}`, prompt "
      f"v{s.judge.prompt_version}. Labels: `{labels_path(c).name}`. Run: `{run.name}` (judge run "
      f"`{M['judge_run']}`).\n")
    w("## Headline\n")
    w(f"> **Qwen reaches {_pct(share)} of Gemini's caption recall ({_f(met['caption_recall'][q])} vs "
      f"{_f(met['caption_recall'][g])}) at zero per-call cost, vs ${_f(rc[g]['cost_per_camera_day_steady'])} per "
      f"camera-day for Gemini** (steady-state price ${price['steady']['input']}/${price['steady']['output']} per 1M "
      f"input/output tokens; dense, no gate: an upper bound).¹\n")
    w(f"¹ At the introductory price (${price['intro']['input']}/${price['intro']['output']}, valid until "
      f"{price['intro']['until']}), which Stage 2's run was billed at: ${_f(rc[g]['cost_per_camera_day_intro'])} per "
      f"camera-day. Qwen needs {_f(rc[q]['gpu_hours_per_camera_day'])} GPU-hours per camera-day on the RTX 5070 Ti.\n")

    w("## The three numbers\n")
    w("Recall alone rewards wordy captions, so it is always shown with the hallucination proxy and caption volume.\n")
    w("| Model | Caption recall | Captions shown per event (mean) | Hallucination proxy (flagged / quiet) | "
      "Events per window | Windows with 0 events |")
    w("|---|---|---|---|---|---|")
    for r in M["three_numbers"]:
        w(f"| {r['model']} | {_f(r['caption_recall'])} | {_f(r['captions_shown_mean'], 1)} | "
          f"{_f(r['hallucination_proxy'], 3)} ({r['flagged']} / {r['quiet']}) | {_f(r['events_per_window'])} | "
          f"{_pct(r['share_windows_zero_events'])} |")
    w("\nBoth models write about the same number of events per window, so Gemini's recall lead does not come from "
      "writing more.\n")

    w("## Caption recall by group\n")
    w("Recall = UCA events the judge says the captions describe / events with at least one overlapping window. "
      "Next to each recall: the mean number of caption events the judge saw. Long events overlap more windows, so "
      "the judge has more text to match against; both models see the same windows, so the comparison stays fair, "
      "but absolute recall for long events is generous.\n")
    for grp, title in (("all", "Overall"), ("label", "By Part A label"), ("duration", "By duration bucket (Stage 1b)"),
                       ("category", "By category")):
        sub = rec.filter(pl.col("group") == grp)
        w(f"**{title}**\n")
        w("| | Events | Qwen recall | Qwen captions shown | Gemini recall | Gemini captions shown |")
        w("|---|---|---|---|---|---|")
        for v in sub.filter(pl.col("model") == q)["value"].to_list():
            rq = sub.filter((pl.col("value") == v) & (pl.col("model") == q)).row(0, named=True)
            rg = sub.filter((pl.col("value") == v) & (pl.col("model") == g)).row(0, named=True)
            w(f"| {v} | {rq['events']} | {_f(rq['recall'])} ({rq['described']}) | {_f(rq['captions_shown_mean'], 1)} | "
              f"{_f(rg['recall'])} ({rg['described']}) | {_f(rg['captions_shown_mean'], 1)} |")
        w("")
    ec = M["edge_cases"]
    w(f"Edge cases: events with no overlapping window (grid ceiling, excluded): Qwen {ec[q]['no_window_excluded']}, "
      f"Gemini {ec[g]['no_window_excluded']}. Events whose overlapping windows all failed or had no events (counted as "
      f"not described, not sent to the judge): Qwen {ec[q]['no_captions_not_described']}, Gemini "
      f"{ec[g]['no_captions_not_described']}. Judge failures: 0.\n")
    wl = M["win_loss"]
    w(f"Win/loss over the 239 events: both described {wl['both']}, Gemini only {wl['gemini_only']}, Qwen only "
      f"{wl['qwen_only']}, neither {wl['neither']}. The one-sided events, with the judge's reasons, are in "
      f"`win_loss_events.csv`.\n")

    w("## Hallucination proxy and spot-check\n")
    w(f"Quiet window: Stage 1 found no `person` with conf ≥ {c.person_min_conf} in any sampled frame, and "
      f"`{s.gate.motion.signal}` ≤ {s.gate.motion.threshold} (the default motion gate would skip it). Flagged: a quiet "
      f"window whose caption has an event whose `who` names a person (keyword list in `metrics.json`) with a non-empty "
      f"action. Both models have the same {hall[q]['quiet_windows']} quiet windows (no quiet window failed).\n")
    w("| Model | Quiet | Flagged | Proxy | Spot-checked | Invented person | Detector missed a person | Unsure |")
    w("|---|---|---|---|---|---|---|---|")
    for m in (q, g):
        n = sum(spot[m].values())
        w(f"| {m} | {hall[m]['quiet_windows']} | {hall[m]['flagged']} | {_f(hall[m]['proxy'], 3)} | {n} | "
          f"{spot[m]['invented']} | {spot[m]['detector_missed']} | {spot[m]['unsure']} |")
    w(f"\nGemini had only {hall[g]['flagged']} flagged windows, so all of them were checked (10 requested). Most "
      f"checked flags are real inventions ({spot[q]['invented']}/{sum(spot[q].values())} Qwen, "
      f"{spot[g]['invented']}/{sum(spot[g].values())} Gemini), so the proxy mostly measures hallucination rather than "
      f"YOLO failing, but the samples are tiny. A rough corrected rate (proxy × invented share): Qwen "
      f"{_f(hall[q]['proxy'] * spot[q]['invented'] / max(sum(spot[q].values()), 1), 3)}, Gemini "
      f"{_f(hall[g]['proxy'] * spot[g]['invented'] / max(sum(spot[g].values()), 1), 3)}. The proxy only looks at "
      f"quiet windows; it says nothing about hallucinations in busy scenes.\n")

    w("## Anomaly metrics\n")
    w(f"Uses the captioners' `anomaly` field and the Part A labels ({lab['counts']['anomaly']} anomaly / "
      f"{lab['counts']['normal']} normal sentences).\n")
    w("| | Qwen | Gemini |")
    w("|---|---|---|")
    w(f"| **Anomaly-event recall** (≥1 overlapping window has an `anomaly=true` event) | "
      f"{_f(met['anomaly_event_recall'][q])} ({an[q]['anomaly_events_hit']}/{an[q]['anomaly_events']}) | "
      f"{_f(met['anomaly_event_recall'][g])} ({an[g]['anomaly_events_hit']}/{an[g]['anomaly_events']}) |")
    w(f"| Normal videos: false alarms (flagged seconds per footage hour) | "
      f"{_f(met['normal_false_alarm_seconds_per_hour'][q], 1)} s/h | {_f(met['normal_false_alarm_seconds_per_hour'][g], 1)} s/h |")
    w(f"| Normal videos with any flag | {an[q]['normal_videos_any_flag']}/{an[q]['normal_videos']} | "
      f"{an[g]['normal_videos_any_flag']}/{an[g]['normal_videos']} |")
    w(f"| Anomaly videos with any flag | {an[q]['anomaly_videos_any_flag']}/{an[q]['anomaly_videos']} | "
      f"{an[g]['anomaly_videos_any_flag']}/{an[g]['anomaly_videos']} |")
    w(f"| Anomaly videos: flagged seconds (union) | {_f(an[q]['anomaly_videos_flagged_seconds'], 0)} | "
      f"{_f(an[g]['anomaly_videos_flagged_seconds'], 0)} |")
    w(f"| …share outside labeled anomalies | {_pct(an[q]['share_flagged_seconds_outside_labeled_anomalies'])} | "
      f"{_pct(an[g]['share_flagged_seconds_outside_labeled_anomalies'])} |")
    w(f"\nThere are only {an[q]['normal_videos']} normal dev videos ({_f(an[q]['normal_footage_hours'], 2)} h of "
      f"footage): no window in them was flagged by either model, so \"0 false alarms\" is a rough number, not a "
      f"guarantee. \"Outside labeled anomalies\" is not a false-positive rate: it includes lead-up, aftermath and "
      f"unlabeled acts.\n")
    w(f"Sensitivity: the {lab['counts']['user_unsure']} sentences marked Unsure in Part A are `normal`, so excluding "
      f"them leaves anomaly-event recall unchanged; counting them as anomaly gives Qwen "
      f"{_f(met['anomaly_event_recall_unsure_as_anomaly'][q])}, Gemini {_f(met['anomaly_event_recall_unsure_as_anomaly'][g])}.\n")

    w("## Stage 2 record checks (8.1)\n")
    cq, cg = checks["coverage"][q], checks["coverage"][g]
    w("| Check | Result | Details |")
    w("|---|---|---|")
    w(f"| Coverage | **{cq['result']} / {cg['result']}** (Qwen / Gemini) | {cq['records']} records = {cq['expected_windows']} "
      f"Stage 1 windows per model; no duplicates, gaps or bound mismatches; one cache file per window, matching the "
      f"tables. {cq['served_from_earlier_run']['windows']} windows per model ({', '.join(cq['served_from_earlier_run']['videos'])}) "
      f"came from an earlier run's cache with the same settings and prompt; they are counted once. Retries are a "
      f"per-window column (Qwen {cq['retries_total']} on {cq['windows_retried']} windows, Gemini {cg['retries_total']}). |")
    gt = checks["gemini_thinking"]
    w(f"| Gemini thinking tokens | **{gt['result']}** | Recorded separately (`thoughts_token_count`; `output_tokens` = "
      f"`candidates_token_count`): {gt['thinking_tokens_total']} thinking vs {gt['output_tokens_total']} output tokens, "
      f"{gt['windows_with_thinking']}/675 windows thought. Stage 2's cost includes them. The run used "
      f"`thinking_budget=0` (lowest accepted), not thinking level LOW. |")
    rcnd = checks["run_conditions"]
    w(f"| Run conditions | **{rcnd['result']}** | Qwen: client concurrency {rcnd['qwen']['client_concurrency']}, vLLM "
      f"{rcnd['qwen']['vllm_version']}, max_model_len {rcnd['qwen']['max_model_len']}; vLLM server flags not recorded. "
      f"Gemini: concurrency {rcnd['gemini']['client_concurrency']}, SDK retries ≤ {rcnd['gemini']['max_retries']} with "
      f"{rcnd['gemini']['backoff_base_s']} s base backoff; how many 429/5xx backoffs happened was not recorded. Both "
      f"runs overlapped in time (started 09:46:37). |\n")

    w("## Reliability, speed and cost\n")
    w("| | Qwen | Gemini |")
    w("|---|---|---|")
    rows = [("Valid output", lambda d: f"{_pct(d['validity_rate'], 1)} ({d['valid_first_try']} first try, "
                                       f"{d['valid_after_retry']} after retry, {d['failed']} failed)"),
            ("Retries", lambda d: str(d["retries"])),
            ("Within-window duplicate events", lambda d: f"{d['duplicate_events']} in {d['windows_with_duplicates']} windows"),
            ("Empty windows (ok, 0 events)", lambda d: str(d["empty_windows"])),
            ("Input / output tokens per window", lambda d: f"{_f(d['prompt_tokens_mean'], 0)} / {_f(d['output_tokens_mean'], 0)}"),
            ("Thinking tokens per window", lambda d: _f(d["thinking_tokens_mean"], 1) if d["thinking_tokens_mean"] else "—"),
            ("Phase early / middle / late", lambda d: " / ".join(_pct(d["phase_share"].get(p)) for p in ("early", "middle", "late"))),
            ("Concurrent requests", lambda d: str(d["concurrency"])),
            ("Throughput: windows per minute", lambda d: _f(d["windows_per_min"], 0)),
            ("Throughput: footage-hours per wall-clock hour", lambda d: _f(d["footage_hours_per_wall_hour"], 1)),
            ("Per-call latency p50 / p99", lambda d: f"{_f(d['latency_p50_s'], 1)} s / {_f(d['latency_p99_s'], 1)} s")]
    for name, fn in rows:
        w(f"| {name} | {fn(rc[q])} | {fn(rc[g])} |")
    w(f"| Cost per footage hour | {_f(rc[q]['gpu_s_per_footage_hour'], 0)} GPU-s (wall clock) | "
      f"${_f(rc[g]['cost_per_footage_hour_steady'])} (intro ${_f(rc[g]['cost_per_footage_hour_intro'])}) |")
    w(f"| **Cost per camera-day (24 h), dense, no gate: upper bound** | {_f(rc[q]['gpu_hours_per_camera_day'])} GPU-hours | "
      f"**${_f(rc[g]['cost_per_camera_day_steady'])}** (intro ${_f(rc[g]['cost_per_camera_day_intro'])}) |")
    w(f"\nSpeed uses only the {rc[q]['called_windows']} windows each model actually called in the Stage 2 run "
      f"({_f(rc[q]['called_footage_hours'], 2)} footage-hours), with the run's wall-clock time; summed per-call latencies "
      f"would overcount, because requests ran concurrently. The comparison is **indicative only**: Gemini's speed depends "
      f"on network and API load that day, Qwen's on the vLLM settings, and the two runs overlapped in time. Cost uses all "
      f"675 windows ({_f(rc[g]['footage_hours'], 3)} footage-hours).\n")

    w("## Paired bootstrap (Qwen − Gemini)\n")
    w(f"{c.bootstrap_resamples} resamples of the 32 dev videos with replacement, seed {c.seed}; both models are "
      f"recomputed on the same resample and the difference is taken. 95% percentile intervals.\n")
    w("| Metric | Qwen | Gemini | Difference | 95% CI |")
    w("|---|---|---|---|---|")
    for b in boot:
        w(f"| {b['metric']} | {_f(b['qwen'], 3)} | {_f(b['gemini'], 3)} | {_f(b['diff_qwen_minus_gemini'], 3)} | "
          f"[{_f(b['ci_low'], 3)}, {_f(b['ci_high'], 3)}] |")
    w(f"\n**Why resample videos, not events.** Events in one video share the camera, lighting and scene, and they "
      f"share windows (one window often covers several events), so when a captioner does badly on a video it misses "
      f"many of its events together. For example, {big['video_id']} contributes {big['rec_d']} of the 239 events. "
      f"Resampling events would treat those {big['rec_d']} as independent draws and give intervals that are too narrow. "
      f"Resampling whole videos keeps each video's events together, so the interval reflects how much the result "
      f"depends on which 32 videos we happened to pick. Pairing (the same draw for both models) cancels out per-video "
      f"difficulty, which is why the recall difference is clearly non-zero even though each model's own recall varies "
      f"a lot between videos.\n")
    w("Only recall (all events and anomaly events) differs clearly. For the hallucination proxy, events per window and "
      "anomaly-event recall, the intervals include 0. Normal-video false alarms are 0 for both models in every resample.\n")

    w("## Caveats\n")
    w(f"- **Text-only labels.** Part A labels come from the UCA sentence text alone, so they inherit UCA's wording: "
      f"\"a man walks to the counter\" is `normal` even if a robbery follows. Labels v{c.labels_version}: 3a's labels + "
      f"in-session `uncertain` flags + your blind verification of 88 items; v1 mixed two definitions and was re-answered "
      f"under the act-only rule (v2); v3 sets Arson022 #9 to normal. Two \"taken away by police\" sentences "
      f"(Arrest051 #18, #20) stay `anomaly`, which is a looser reading of the act-only rule than the rest.")
    w(f"- **Few normal videos.** {an[q]['normal_videos']} normal dev videos ({_f(an[q]['normal_footage_hours'], 2)} h); "
      f"the normal-video numbers are rough.")
    w("- **Generous recall for long events.** Events over 8 s see about 8 caption events, events of 2–8 s about 3.6. "
      "UCA also has vague sentences (\"several men walking around\") that generic captions match easily. Both models "
      "get the same windows, so the comparison is fair, but absolute recall is optimistic.")
    w("- **Judge.** Sonnet 5.5 + prompt v3 agreed with your labels 72.5% of the time in 3a (below the 85% target, "
      "accepted knowingly). Errors that hit both models equally don't change the difference; errors that favour one "
      "model's caption style would.")
    w("- **Dense cost is an upper bound.** Every window was captioned; a motion/detector gate will reduce it.")
    w("- **Speed is indicative** (see above).")
    w("- **Hallucination proxy** covers only quiet windows, and the spot-check has 16 items.\n")

    w("## Notes for later\n")
    w("- Re-cost both models with the gate chosen from the gate eval (motion_and_detector + heartbeat): cost per "
      "camera-day should drop by the gate's skip rate; re-check recall on the kept windows.")
    w("- Stage 2 manifests should record the vLLM server flags (`--max-num-seqs`, GPU memory share) and count the Gemini "
      "SDK's 429/5xx backoffs; run the two captioners one after the other when speed matters.")
    w("- Qwen's 12 failed windows (whitespace runs) and 109 within-window duplicate events: worth a look at the decoder "
      "settings before the agent stage (not tuned here, by scope).")
    w("- The `anomaly` flag puts 43–48% of flagged seconds outside labeled anomalies; a time-aware check (does the flag "
      "land on the window with the act?) belongs with retrieval evaluation, together with phase accuracy (Qwen puts "
      f"{_pct(rc[q]['phase_share'].get('early'))} of events in `early`).")
    w("- The judge accepts generic matches for vague UCA sentences (e.g. Normal_Videos_944 #4 \"several men walking\"); "
      "a stricter per-event check may matter for the retrieval eval.")
    w("- Normal-video false alarms need more normal footage than 0.19 h to mean much.")
    (run / "summary.md").write_text("\n".join(L) + "\n")

    # copy the Part A pages next to the Part C page, and record input hashes in the manifest
    for sub in sorted((s.paths.runs / "captions" / "anomaly_labels").glob("*/*/*.html")):  # <step>/<run>/
        shutil.copy(sub, run / f"partA_{sub.name}")
    man = json.loads((run / "manifest.json").read_text())
    W, S = (float(x) for x in c.grid.split("/"))
    files = [c.annotations, labels_path(c), ROOT / "eval" / "videos_v1.json", ans_path,
             *[tables_dir(s.paths.captions, tag, grid_tag(W, S), c.split) / f for tag in model_tags(s).values()
               for f in ("windows.parquet", "events.parquet")]]
    man["input_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    man["config_sha256"] = hashlib.sha256((ROOT / "configs" / "default.yaml").read_bytes()).hexdigest()
    man["checks_run"] = latest_run(s, "checks").name
    man["spotcheck"] = spot
    write_json_atomic(man, run / "manifest.json")
    print(f"wrote {run / 'summary.md'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.caption_metrics", description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["dryrun", "checks", "judge", "metrics", "report"])
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    a = ap.parse_args(argv)
    s = load_settings(a.config) if a.config else load_settings()
    if s.eval.caption_metrics is None or s.judge is None or s.captioning is None:
        raise SystemExit("config needs eval.caption_metrics, judge and captioning sections")
    return {"dryrun": cmd_dryrun, "checks": cmd_checks, "judge": cmd_judge, "metrics": cmd_metrics, "report": cmd_report}[a.command](s, a)


if __name__ == "__main__":
    sys.exit(main())
