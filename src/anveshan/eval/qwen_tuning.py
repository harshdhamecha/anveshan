"""Stage 3c: Qwen3-VL-8B caption tuning on dev, one factor at a time (docs/prompts/stage3c-qwen-tuning-prompt.md).

    uv run python -m anveshan.eval.qwen_tuning split             # eval/dev_tuning_split_v<N>.json
    uv run python -m anveshan.eval.qwen_tuning session           # create the session folder (once)
    uv run python -m anveshan.eval.qwen_tuning run <experiment>  # caption (if needed), score, compare
    uv run python -m anveshan.eval.qwen_tuning noise             # Round 0 noise floor and keep thresholds
    uv run python -m anveshan.eval.qwen_tuning round <round>     # keep rule over one round's experiments
    uv run python -m anveshan.eval.qwen_tuning compare <a> <b>   # paired comparison of any two experiments
    uv run python -m anveshan.eval.qwen_tuning table             # one table with every experiment

An experiment is configs/experiments/qwen_tune/<name>.yaml:

    name: r1_prompt-v2
    round: r1
    model: qwen                   # qwen | gemini
    videos: tuning                # tuning | check (from the split file)
    source: caption               # caption: run the model; stage2: score Stage 2's existing captions
    base: r0_v1-baseline          # settings start from this experiment (null: Stage 2's settings)
    change: {prompt_version: 2}   # the one factor that changes
    compare_to: r0_v1-baseline    # incumbent for the keep rule

Settings (Stage 2 defaults in brackets): prompt_version, sample_fps [captioning.fps], scale [1],
sampling [captioning.qwen.sampling], max_events, max_tokens, run_seed [0]. The run seed changes only
the cache key, so a rerun with identical settings gets fresh captions.

Scoring reuses Stage 3b (anveshan.eval.caption_metrics): same judge, prompt, cache, items, quiet-window
rule and per-video ratio metrics; only the caption source differs.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime
import hashlib
import json
import logging
import math
import random
import sys
import time
from pathlib import Path

import polars as pl
import yaml

from anveshan.config import ROOT, QwenTuningKeepRule, Settings, load_settings

log = logging.getLogger("anveshan.qwen_tuning")
NORMAL = "Normal"
SETTING_KEYS = ("prompt_version", "sample_fps", "scale", "sampling", "max_events", "max_tokens", "run_seed")
DECISION = ("caption_recall", "events_per_window")
EPS = 1e-9  # float slack in threshold comparisons (0.03 must pass a 0.03 threshold)


# ---------------------------------------------------------------- split (pure)


def make_split(videos: list[tuple[str, str]], n_tuning: int, min_normal: int, seed: int) -> dict:
    """Stratified tuning/check split. videos: (video_id, category), Normal = normal videos.

    `min_normal` normal videos go to tuning; the remaining tuning places each take one video from a
    different anomaly category (categories drawn at random), so tuning covers as many anomaly
    categories as it has places. Every draw uses one seeded RNG over sorted inputs: same input,
    same split."""
    rng = random.Random(seed)
    by_cat: dict[str, list[str]] = {}
    for v, c in sorted(videos):
        by_cat.setdefault(c, []).append(v)
    normals = by_cat.get(NORMAL, [])
    if len(normals) < min_normal:
        raise ValueError(f"only {len(normals)} normal videos, need {min_normal}")
    tuning = rng.sample(normals, min_normal)
    cats = sorted(c for c in by_cat if c != NORMAL)
    n_anom = n_tuning - min_normal
    if n_anom > len(cats):
        raise ValueError(f"{n_anom} anomaly places but only {len(cats)} categories")
    for c in rng.sample(cats, n_anom):
        tuning.append(rng.choice(by_cat[c]))
    tuning = sorted(tuning)
    check = sorted(v for v, _ in videos if v not in tuning)
    return {"tuning": tuning, "check": check}


def split_path(s: Settings) -> Path:
    return ROOT / "eval" / f"dev_tuning_split_v{s.eval.qwen_tuning.split_version}.json"


def load_split(s: Settings) -> dict:
    p = split_path(s)
    if not p.exists():
        raise SystemExit(f"no {p}; run `split` first")
    return json.loads(p.read_text())


# ---------------------------------------------------------------- experiments (pure)


def stage2_settings(s: Settings) -> dict:
    c = s.captioning
    return {"prompt_version": c.prompt_version, "sample_fps": float(c.fps), "scale": 1.0,
            "sampling": dict(c.qwen.sampling), "max_events": c.max_events, "max_tokens": c.max_tokens,
            "run_seed": 0}


def load_experiment(s: Settings, name: str) -> dict:
    p = s.eval.qwen_tuning.experiments_dir / f"{name}.yaml"
    if not p.exists():
        raise SystemExit(f"no experiment config {p}")
    e = yaml.safe_load(p.read_text())
    if e.get("name") != name:
        raise SystemExit(f"{p}: name {e.get('name')!r} != file name {name!r}")
    bad = set(e.get("change") or {}) - set(SETTING_KEYS)
    if bad:
        raise SystemExit(f"{p}: unknown settings {sorted(bad)}")
    e.setdefault("model", "qwen")
    e.setdefault("videos", "tuning")
    e.setdefault("source", "caption")
    e.setdefault("judge_run_tag", "")
    e["_path"] = p
    return e


def resolve_settings(name: str, load, defaults: dict) -> dict:
    """Settings of an experiment: its base's settings (recursively) with its `change` applied."""
    e = load(name)
    base = resolve_settings(e["base"], load, defaults) if e.get("base") else copy.deepcopy(defaults)
    for k, v in (e.get("change") or {}).items():
        base[k] = copy.deepcopy(v)
    base["sample_fps"], base["scale"] = float(base["sample_fps"]), float(base["scale"])
    return base


def playback_fps(sample_fps: float, server_fps: float) -> float:
    """Clip playback rate. vLLM's Qwen3-VL loader samples a clip at server_fps of playback: a clip
    played at or below it keeps every frame on its real timeline (probe 2026-12-15: 8 frames at
    1 fps -> 363 tokens), one played faster loses frames (32 frames at 4 fps -> 715 tokens = 16
    frames). Above server_fps the clip is therefore played at server_fps: every frame arrives
    (1425 tokens) but the model's timeline is stretched by sample_fps / server_fps."""
    return min(sample_fps, server_fps)


def tuning_key_part(settings: dict, playback: float, interp: str | None) -> dict:
    """What the tuning runner adds to Stage 2's cache key inputs: everything Stage 2's key can't see."""
    return {"sample_fps": settings["sample_fps"], "playback_fps": playback, "scale": settings["scale"],
            "interp": interp if settings["scale"] != 1 else None, "run_seed": settings["run_seed"]}


def experiment_key_inputs(clip_meta: dict, model_id: str, prompt_version: int, prompt_sha256: str,
                          settings: dict, request_settings: dict, playback: float, interp: str | None) -> dict:
    """Caption cache key inputs: Stage 2's (clip, model, prompt, max_events, request settings incl.
    sampling and max_tokens) plus the tuning part (fps, playback, scale, run seed)."""
    from anveshan.caption.cache import key_inputs

    ki = key_inputs(clip_meta, model_id, prompt_version, prompt_sha256, settings["max_events"], request_settings)
    ki["tuning"] = tuning_key_part(settings, playback, interp)
    return ki


def settings_hash(model: str, settings: dict) -> str:
    return hashlib.sha256(json.dumps({"model": model, **settings}, sort_keys=True).encode()).hexdigest()


def video_tokens(n_frames: int, width: int, height: int, patch_px: int, temporal_patch: int,
                 overhead_per_pair: int, overhead_fixed: int = 0) -> int:
    """Qwen3-VL video prompt tokens: per group of `temporal_patch` frames, (h/32)(w/32) tokens after
    rounding each side to a multiple of 32 (smart_resize), plus a timestamp overhead."""
    h = max(patch_px, round(height / patch_px) * patch_px)
    w = max(patch_px, round(width / patch_px) * patch_px)
    groups = math.ceil(n_frames / temporal_patch)
    return groups * ((h // patch_px) * (w // patch_px) + overhead_per_pair) + overhead_fixed


# ---------------------------------------------------------------- keep rule (pure)


def thresholds(noise_recall: float, rule: QwenTuningKeepRule) -> dict:
    return {"recall_gain_min": max(rule.min_recall_gain, rule.noise_multiplier * noise_recall),
            "events_per_window_rise_max": rule.max_events_per_window_rise}


def keep_decision(incumbent: dict, candidate: dict, noise_recall: float, rule: QwenTuningKeepRule) -> dict:
    """Section 6: the candidate replaces the incumbent only if BOTH hold:
    recall gain >= max(min_recall_gain, noise_multiplier x noise) and events/window rise <= max rise.
    Anything else (ties, near-misses) keeps the incumbent."""
    th = thresholds(noise_recall, rule)
    gain = candidate["caption_recall"] - incumbent["caption_recall"]
    rise = candidate["events_per_window"] - incumbent["events_per_window"]
    recall_ok = gain >= th["recall_gain_min"] - EPS
    epw_ok = rise <= th["events_per_window_rise_max"] + EPS
    failed = [n for n, ok in (("recall gain", recall_ok), ("events per window", epw_ok)) if not ok]
    return {"keep": recall_ok and epw_ok, "recall_gain": gain, "events_per_window_rise": rise, **th,
            "recall_ok": recall_ok, "events_per_window_ok": epw_ok,
            "decided_by": "both conditions hold" if not failed else "failed: " + " and ".join(failed)}


def round_winner(incumbent: str, decisions: dict[str, dict], recall: dict[str, float]) -> str:
    """Kept candidates compete on recall; none kept -> the incumbent stays."""
    kept = [n for n, d in decisions.items() if d["keep"]]
    return max(kept, key=lambda n: (recall[n], n)) if kept else incumbent


# ---------------------------------------------------------------- folders


def session_root(s: Settings, model: str = "qwen") -> Path:
    return s.paths.runs / "captions" / "tuning" / model


def current_session(s: Settings) -> Path:
    sessions = sorted(p for p in session_root(s).glob("????-??-??_????") if p.is_dir())
    if not sessions:
        raise SystemExit("no tuning session; run `session` first")
    return sessions[-1]


def experiment_dir(s: Settings, e: dict) -> Path:
    if e["model"] == "gemini":
        sess = current_session(s)
        gem = session_root(s, "gemini") / sess.name  # same timestamp as the Qwen session it belongs to
        return gem / e.get("folder_name", e["name"])
    return current_session(s) / e["name"]


# ---------------------------------------------------------------- captioning


def _interp(name: str) -> int:
    import cv2

    return {"cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[name]


def build_tuning_clips(video_path: Path, windows: list, fps: float, playback: float, scale: float,
                       interp: str, crf: int, root: Path, force: bool = False) -> dict[int, dict]:
    """Model-input clips for settings Stage 2's clips don't cover (other fps, upscaled frames).
    Same sampler, frame-to-window rule and encoder as Stage 2 (caption.clips); frames are resized
    before encoding and the clip plays at `playback` fps."""
    import cv2
    import numpy as np

    from anveshan.caption.clips import (
        CLIP_FORMAT_VERSION,
        encode_frames,
        file_sha256,
        load_clip_meta,
    )
    from anveshan.ingest.decode import sample_frames
    from anveshan.ingest.windows import window_frame_mask

    sha = file_sha256(video_path)
    paths = {w.window_idx: (root / w.video_id / f"{w.window_idx:04d}.mp4", root / w.video_id / f"{w.window_idx:04d}.json")
             for w in windows}

    def ok(w) -> bool:
        m = load_clip_meta(paths[w.window_idx][1])
        return bool(m and paths[w.window_idx][0].exists() and m["video_sha256"] == sha and m["start"] == w.start
                    and m["end"] == w.end and m["fps"] == fps and m["playback_fps"] == playback
                    and m["scale"] == scale and m["interp"] == interp and m["crf"] == crf
                    and m["clip_format_version"] == CLIP_FORMAT_VERSION)

    todo = [w for w in windows if force or not ok(w)]
    if todo:
        frames = list(sample_frames(video_path, fps))
        t = np.array([f.t for f in frames])
        for w in todo:
            sel = np.flatnonzero(window_frame_mask(t, w.start, w.end, w.is_last))
            if sel.size == 0:
                log.warning("%s window %d: no frames", w.video_id, w.window_idx)
                continue
            imgs = [frames[i].image for i in sel]
            if scale != 1:
                imgs = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=_interp(interp)) for im in imgs]
            imgs = [im[: im.shape[0] - im.shape[0] % 2, : im.shape[1] - im.shape[1] % 2] for im in imgs]
            clip, meta_p = paths[w.window_idx]
            encode_frames(imgs, playback, clip, crf)
            meta = {"video_id": w.video_id, "window_idx": w.window_idx, "start": w.start, "end": w.end,
                    "video_sha256": sha, "fps": fps, "playback_fps": playback, "scale": scale, "interp": interp,
                    "crf": crf, "clip_format_version": CLIP_FORMAT_VERSION, "n_frames": int(sel.size),
                    "frame_times": [round(float(t[i]), 4) for i in sel], "width": imgs[0].shape[1],
                    "height": imgs[0].shape[0], "audio": False, "clip_sha256": file_sha256(clip)}
            meta_p.write_text(json.dumps(meta, indent=1))
    return {i: m for i, (_, mp) in paths.items() if (m := load_clip_meta(mp))}


def make_jobs(s: Settings, e: dict, st: dict, vids: list[str], client, force_clips: bool = False) -> list:
    """Stage 2 jobs (caption.runner.Job) for the experiment's settings and videos."""
    from anveshan.caption.__main__ import load_windows
    from anveshan.caption.cache import cache_path
    from anveshan.caption.clips import Window, build_model_clips, model_clip_paths
    from anveshan.caption.prompt import load_prompt
    from anveshan.caption.runner import Job
    from anveshan.ingest.runlog import grid_tag
    from anveshan.ingest.videos import load_videos

    cfg, qt = s.captioning, s.eval.qwen_tuning
    W, S = cfg.grid.length_s, cfg.grid.stride_s
    grid = grid_tag(W, S)
    entries = load_videos(s, "dev", vids)
    windows, _, _ = load_windows(s, entries, W, S, "none", None)
    prompt = load_prompt(st["prompt_version"])
    pb = playback_fps(st["sample_fps"], cfg.qwen.server_video_fps)
    stage2_clips = st["sample_fps"] == cfg.fps and st["scale"] == 1
    tag = cache_tag(s, e, st)
    req = client.request_settings()
    jobs = []
    for en in entries:
        vw = windows.filter(pl.col("video_id") == en.video_id)
        ws = [Window(en.video_id, r["window_idx"], r["start"], r["end"], r["_last"]) for r in vw.iter_rows(named=True)]
        if stage2_clips:
            metas = build_model_clips(en.path, ws, cfg.fps, cfg.clip_crf, s.paths.clips, grid, force=force_clips)
            clip_of = {w.window_idx: model_clip_paths(s.paths.clips, grid, cfg.fps, w)[0] for w in ws}
        else:
            root = s.paths.clips / "tune" / f"fps{st['sample_fps']:g}_pb{pb:g}_x{st['scale']:g}" / grid
            metas = build_tuning_clips(en.path, ws, st["sample_fps"], pb, st["scale"], qt.upscale_interpolation,
                                       cfg.clip_crf, root, force=force_clips)
            clip_of = {w.window_idx: root / w.video_id / f"{w.window_idx:04d}.mp4" for w in ws}
        for w in ws:
            if w.window_idx not in metas:
                continue
            m = metas[w.window_idx]
            system, user = prompt.render(st["max_events"], w.end - w.start)
            ki = experiment_key_inputs(m, client.model_id, prompt.version, prompt.sha256, st, req, pb,
                                       qt.upscale_interpolation)
            jobs.append(Job(en.video_id, w.window_idx, w.start, w.end, clip_of[w.window_idx], m, system, user, ki,
                            cache_path(tuning_cache_root(s), tag, grid, "dev", en.video_id, w.window_idx)))
    return jobs


def tuning_cache_root(s: Settings) -> Path:
    """Parent of every tuning cache, kept apart from the chosen models' folders in paths.captions."""
    return s.paths.captions / s.eval.qwen_tuning.cache_dir


def cache_folder(s: Settings, e: dict, st: dict) -> str:
    """The experiment's caption cache, relative to paths.captions."""
    if e["source"] == "stage2":  # read in place from the chosen model's folder
        return s.captioning.qwen.stage2_tag if e["model"] == "qwen" else s.captioning.gemini.tag
    return f"{s.eval.qwen_tuning.cache_dir}/{cache_tag(s, e, st)}"


def cache_tag(s: Settings, e: dict, st: dict) -> str:
    base = s.captioning.qwen.stage2_tag if e["model"] == "qwen" else s.captioning.gemini.tag
    return f"{base}__tune_{settings_hash(e['model'], st)[:12]}"


def make_model_client(s: Settings, e: dict, st: dict):
    from anveshan.caption.clients import GeminiClient, QwenVllmClient

    cfg = s.captioning
    pb = playback_fps(st["sample_fps"], cfg.qwen.server_video_fps)
    upd = {"prompt_version": st["prompt_version"], "max_events": st["max_events"], "max_tokens": st["max_tokens"]}
    if e["model"] == "qwen":
        c = cfg.model_copy(update={**upd, "qwen": cfg.qwen.model_copy(update={"sampling": dict(st["sampling"])})})
        return QwenVllmClient(c)
    # Gemini reads VideoMetadata(fps=cfg.fps) as the playback rate: the clip's own rate keeps every frame
    return GeminiClient(cfg.model_copy(update={**upd, "fps": pb}), s)


def failure_kinds(records: list[dict]) -> dict:
    """Attempts that hit the max-token cap or the whitespace loop (both are invalid outputs)."""
    from anveshan.caption.clients import WHITESPACE_ABORT

    att = [a for r in records for a in r.get("attempts", [])]
    return {"attempts": len(att),
            "attempts_max_tokens": sum(a.get("finish_reason") in ("length", "MAX_TOKENS") for a in att),
            "attempts_whitespace_loop": sum(a.get("finish_reason") == WHITESPACE_ABORT for a in att),
            "attempts_other_invalid": sum((not a.get("valid", False)) and a.get("finish_reason") not in
                                          ("length", "MAX_TOKENS", WHITESPACE_ABORT) for a in att),
            "windows_with_loop_or_cap": sum(any(a.get("finish_reason") in ("length", "MAX_TOKENS", WHITESPACE_ABORT)
                                                for a in r.get("attempts", [])) for r in records)}


def covered_hours(rows) -> float:
    from anveshan.caption.__main__ import covered_seconds

    return covered_seconds([(v, a, b) for v, a, b in rows]) / 3600


async def caption(s: Settings, e: dict, st: dict, vids: list[str], out: Path) -> dict:
    """Caption the experiment's windows (cache-aware) and write Stage 2-schema tables into `out`."""
    from anveshan.caption.consolidate import build_tables
    from anveshan.caption.runner import run_jobs

    client = make_model_client(s, e, st)
    server = await client.check()
    jobs = make_jobs(s, e, st, vids, client)
    conc = s.captioning.qwen.concurrency if e["model"] == "qwen" else s.captioning.gemini.concurrency
    for noisy in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    t0 = time.monotonic()
    results = await run_jobs(client, jobs, conc, st["max_events"])
    wall = time.monotonic() - t0
    records = [r for r, _ in results]
    events, wins = build_tables(records)
    events.write_parquet(out / "events.parquet")
    wins.write_parquet(out / "windows.parquet")
    called = [(j.video_id, j.start, j.end) for j, (_, hit) in zip(jobs, results, strict=True) if not hit]
    called_h = covered_hours(called)
    info = {"server": server, "request_settings": client.request_settings(), "model_id": client.model_id,
            "cache_tag": cache_tag(s, e, st), "windows": len(jobs), "called_windows": len(called),
            "wall_s": wall if called else None, "called_footage_hours": called_h,
            "footage_hours": covered_hours([(j.video_id, j.start, j.end) for j in jobs]),
            "gpu_s_per_footage_hour": wall / called_h if called and e["model"] == "qwen" else None,
            "frames_per_window_mean": sum(j.clip_meta["n_frames"] for j in jobs) / max(len(jobs), 1),
            "resolution": [jobs[0].clip_meta["width"], jobs[0].clip_meta["height"]] if jobs else None,
            **failure_kinds(records)}
    prev = out / "captioning.json"
    if not called and prev.exists():  # all from cache: keep the speed measured when they were made
        old = json.loads(prev.read_text())
        for k in ("wall_s", "called_footage_hours", "gpu_s_per_footage_hour", "called_windows"):
            info[k] = old.get(k)
        info["served_from_cache"] = True
    write_json(info, prev)
    return info


def stage2_source(s: Settings, e: dict) -> Path:
    from anveshan.caption.cache import tables_dir
    from anveshan.ingest.runlog import grid_tag

    cfg = s.captioning
    tag = cfg.qwen.stage2_tag if e["model"] == "qwen" else cfg.gemini.tag
    return tables_dir(s.paths.captions, tag, grid_tag(cfg.grid.length_s, cfg.grid.stride_s), "dev")  # tuning is dev-only


def caption_tables(s: Settings, e: dict, out: Path, vids: list[str]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(windows, events) of an experiment: its own tables, or Stage 2's read in place (never copied)."""
    d = stage2_source(s, e) if e["source"] == "stage2" else out
    return (pl.read_parquet(d / "windows.parquet").filter(pl.col("video_id").is_in(vids)),
            pl.read_parquet(d / "events.parquet").filter(pl.col("video_id").is_in(vids)))


def stage2_tables(s: Settings, e: dict, vids: list[str], out: Path) -> dict:
    """Stage 2's existing captions for these videos (source: stage2), with their run's speed. The
    tables are read in place from Stage 2's outputs, not copied."""
    from anveshan.eval.caption_metrics import stage2_run_dir

    cfg = s.captioning
    tag = cfg.qwen.stage2_tag if e["model"] == "qwen" else cfg.gemini.tag
    d = stage2_source(s, e)
    wins, _ = caption_tables(s, e, out, vids)
    records = [json.loads((d / r["video_id"] / f"{r['window_idx']:04d}.json").read_text())  # d: the split folder
               for r in wins.iter_rows(named=True)]
    run = stage2_run_dir(s, tag)
    ops = pl.read_csv(run / "ops_summary.csv").row(0, named=True)
    man = json.loads((run / "manifest.json").read_text())
    info = {"stage2_run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
            "stage2_tables": str(d.relative_to(ROOT)) if d.is_relative_to(ROOT) else str(d),
            "server": man.get("server"), "request_settings": man.get("request_settings"), "model_id": man.get("model_id"),
            "cache_tag": tag, "windows": wins.height, "called_windows": None,
            "footage_hours": covered_hours([(r["video_id"], r["start"], r["end"]) for r in wins.iter_rows(named=True)]),
            "gpu_s_per_footage_hour": ops["wall_s_per_footage_hour"] if e["model"] == "qwen" else None,
            "gpu_time_note": "Stage 2's run over all 32 dev videos (wall clock / called footage)",
            "frames_per_window_mean": float(wins["frames_sent"].mean()),
            **failure_kinds(records)}
    write_json(info, out / "captioning.json")
    return info


# ---------------------------------------------------------------- scoring (Stage 3b code)


def score(s: Settings, name: str, out: Path, vids: list[str], wins: pl.DataFrame, evdf: pl.DataFrame,
          run_tag: str = "") -> dict:
    """Stage 3b metrics for one experiment's captions over `vids`; writes them into `out`."""
    from anveshan.eval.caption_metrics import (
        build_items,
        group_events,
        hallucination,
        load_events,
        metric_functions,
        per_video_stats,
        person_max_conf,
        run_judge,
        stage1_motion,
    )
    from anveshan.eval.judge_select import caption_windows_from_tables
    from anveshan.ingest.videos import load_videos

    c = s.eval.caption_metrics
    cat_of = {x.video_id: x.category for x in load_videos(s, "dev") if x.video_id in vids}
    events, _ = load_events(s)
    events = events.filter(pl.col("video_id").is_in(vids))
    wins = wins.sort("video_id", "window_idx")
    caps = {name: caption_windows_from_tables(wins, evdf)}
    items = build_items(events, caps, c.min_overlap_s)
    rows, jsum = run_judge(s, items, run_tag=run_tag)
    res = pl.DataFrame(rows).join(events.select("event_id", "video_id", "category", "start", "end", "label",
                                                "user_unsure", "sentence"), on="event_id", how="left")
    res.write_parquet(out / "judge_results.parquet")
    res.drop("sentence").write_csv(out / "judge_results.csv")
    elig = res.filter(pl.col("status") != "no_window").with_columns(pl.col("described").fill_null(False))

    wm = {name: wins.join(stage1_motion(s, vids), on=["video_id", "window_idx"], how="left")}
    evs = {name: group_events(evdf)}
    pmax = person_max_conf(s, wm[name])
    flagged, hall = hallucination(s, wm, evs, pmax, [name])
    pl.DataFrame(flagged, schema={"model": pl.String, "video_id": pl.String, "window_idx": pl.Int64,
                                  "start": pl.Float64, "end": pl.Float64, "person_max_conf": pl.Float64,
                                  "motion": pl.Float64, "caption": pl.String}).write_csv(out / "flagged_windows.csv")
    stats = per_video_stats(s, events, elig, wm, evs, caps, pmax, flagged, vids, cat_of, [name])
    pl.DataFrame([{"video_id": v, **stats[name][v]} for v in vids]).write_csv(out / "per_video_stats.csv")
    mf = metric_functions(stats)
    m = {k: f(name, vids) for k, f in mf.items()}
    ok = wins.filter(pl.col("status") == "ok")
    nv = [v for v in vids if cat_of[v] == NORMAL]
    m.update({
        "events": elig.height, "described": int(elig["described"].sum()),
        "no_window_excluded": res.filter(pl.col("status") == "no_window").height,
        "no_captions": res.filter(pl.col("status") == "no_captions").height,
        "quiet_windows": hall[name]["quiet_windows"], "flagged_windows": hall[name]["flagged"],
        "quiet_failed_excluded": hall[name]["quiet_but_failed_excluded"],
        "anomaly_events": sum(stats[name][v]["an_n"] for v in vids),
        "anomaly_events_hit": sum(stats[name][v]["an_hit"] for v in vids),
        "normal_videos": len(nv), "normal_footage_hours": sum(stats[name][v]["foot_sec"] for v in nv) / 3600,
        "normal_flagged_seconds": sum(stats[name][v]["flag_sec"] for v in nv),
        "windows": wins.height, "windows_ok": ok.height,
        "valid_first_try": int(wins["valid_first_try"].sum()),
        "valid_after_retry": int(((wins["status"] == "ok") & ~wins["valid_first_try"]).sum()),
        "failed": int((wins["status"] != "ok").sum()), "retries": int(wins["retries"].sum()),
        "validity_rate": ok.height / wins.height if wins.height else float("nan"),
        "duplicate_events": int(wins["n_duplicates"].sum()),
        "prompt_tokens_mean": wins["prompt_tokens"].mean(), "prompt_tokens_max": wins["prompt_tokens"].max(),
        "output_tokens_mean": wins["output_tokens"].mean(),
        "thinking_tokens_mean": wins["thinking_tokens"].mean() if wins["thinking_tokens"].null_count() < wins.height else None,
        "judge": jsum,
    })
    write_json(m, out / "metrics.json")
    return m


def load_stats(d: Path) -> dict[str, dict]:
    df = pl.read_csv(d / "per_video_stats.csv")
    return {r["video_id"]: r for r in df.iter_rows(named=True)}


def compare(s: Settings, a_dir: Path, b_dir: Path, a: str, b: str) -> dict:
    """a vs b on the videos both scored: paired bootstrap (a - b) for the main metrics, and win/loss events."""
    from anveshan.eval.caption_metrics import metric_functions
    from anveshan.eval.caption_stats import paired_bootstrap

    sa, sb = load_stats(a_dir), load_stats(b_dir)
    vids = sorted(set(sa) & set(sb))
    if len(vids) != len(sa) or len(vids) != len(sb):
        raise SystemExit(f"{a} and {b} were scored on different videos")
    mf = metric_functions({a: sa, b: sb})
    c = s.eval.caption_metrics
    boot = {}
    for name in ("caption_recall", "events_per_window", "hallucination_proxy", "anomaly_event_recall",
                 "normal_false_alarm_seconds_per_hour", "caption_recall_anomaly_events"):
        r = paired_bootstrap(vids, mf[name], c.bootstrap_resamples, c.seed, models=(a, b))
        boot[name] = {"a": mf[name](a, vids), "b": mf[name](b, vids), "diff": r["diff"],
                      "ci_low": r["ci_low"], "ci_high": r["ci_high"], "valid_resamples": r["valid_resamples"]}
    ja = pl.read_parquet(a_dir / "judge_results.parquet").filter(pl.col("status") != "no_window")
    jb = pl.read_parquet(b_dir / "judge_results.parquet").filter(pl.col("status") != "no_window")
    w = (ja.select("event_id", pl.col("described").fill_null(False).alias("a"), pl.col("reason").alias("a_reason"))
         .join(jb.select("event_id", pl.col("described").fill_null(False).alias("b"), pl.col("reason").alias("b_reason")),
               on="event_id", how="inner"))
    only_a = w.filter(pl.col("a") & ~pl.col("b"))
    only_b = w.filter(~pl.col("a") & pl.col("b"))
    flagged = {}
    for nm, d in ((a, a_dir), (b, b_dir)):
        f = pl.read_csv(d / "flagged_windows.csv", schema_overrides={"caption": pl.String})
        flagged[nm] = {(r["video_id"], r["window_idx"]) for r in f.iter_rows(named=True)}
    return {"a": a, "b": b, "videos": len(vids), "bootstrap": boot,
            "win_loss": {"a_only": only_a.height, "b_only": only_b.height,
                         "both": w.filter(pl.col("a") & pl.col("b")).height,
                         "neither": w.filter(~pl.col("a") & ~pl.col("b")).height},
            "a_only_events": only_a["event_id"].to_list(), "b_only_events": only_b["event_id"].to_list(),
            "flagged_a_not_b": sorted(f"{v}#{i}" for v, i in flagged[a] - flagged[b]),
            "flagged_b_not_a": sorted(f"{v}#{i}" for v, i in flagged[b] - flagged[a])}


# ---------------------------------------------------------------- estimates


def estimate(s: Settings, e: dict, st: dict, vids: list[str], out: Path) -> dict:
    """Before a run: windows, visual tokens, prompt tokens vs max model length, GPU time, judge calls."""
    from anveshan.caption.prompt import load_prompt
    from anveshan.eval.caption_metrics import load_events, stage2_run_dir

    cfg, qt = s.captioning, s.eval.qwen_tuning
    s2 = pl.read_parquet(stage2_source(s, {"model": "qwen"}) / "windows.parquet")
    n_win = s2.filter(pl.col("video_id").is_in(vids)).height
    frames = round(cfg.grid.length_s * st["sample_fps"])
    w, h = 320 * st["scale"], 240 * st["scale"]
    vt = qt.qwen_video_tokens
    vis = video_tokens(frames, w, h, vt.patch_px, vt.temporal_patch, vt.overhead_per_pair, vt.overhead_fixed)
    vis_stage2 = video_tokens(round(cfg.grid.length_s * cfg.fps), 320, 240, vt.patch_px, vt.temporal_patch,
                              vt.overhead_per_pair, vt.overhead_fixed)
    text_stage2 = float(s2["prompt_tokens"].mean()) - vis_stage2
    p1 = load_prompt(cfg.prompt_version).render(cfg.max_events, cfg.grid.length_s)
    pn = load_prompt(st["prompt_version"]).render(st["max_events"], cfg.grid.length_s)
    text = text_stage2 * len("".join(pn)) / len("".join(p1))
    prompt_tokens = vis + text
    ops = pl.read_csv(stage2_run_dir(s, cfg.qwen.stage2_tag) / "ops_summary.csv").row(0, named=True)
    s2_wall_per_win = ops["wall_s_per_footage_hour"] * ops["footage_hours"] / ops["windows"]
    ratio = prompt_tokens / float(s2["prompt_tokens"].mean())
    ev, _ = load_events(s)
    n_events = ev.filter(pl.col("video_id").is_in(vids)).height
    est = {"windows": n_win, "frames_per_window": frames, "frame_size": [int(w), int(h)],
           "visual_tokens_per_window": vis, "text_tokens_per_window_est": round(text),
           "prompt_tokens_per_window_est": round(prompt_tokens),
           "max_tokens": st["max_tokens"], "needs_model_len": round(prompt_tokens) + st["max_tokens"],
           "gpu_s_est": round(n_win * s2_wall_per_win * max(ratio, 1.0)) if e["model"] == "qwen" else None,
           "judge_calls_max": n_events, "judge_cost_max_usd": round(n_events * s.eval.caption_metrics.judge_per_call_usd, 2),
           "note": "GPU time scales Stage 2's wall time per window by the prompt-token ratio (rough); judge "
                   "calls are an upper bound (cached items are free)"}
    write_json(est, out / "estimate.json")
    return est


# ---------------------------------------------------------------- commands


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def setup_logging(path: Path | None = None) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    hs: list[logging.Handler] = [logging.StreamHandler()]
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        hs.append(logging.FileHandler(path))
    for h in hs:
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("httpx", "httpx2", "google_genai", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_split(s: Settings, args) -> int:
    from anveshan.eval.caption_metrics import load_events
    from anveshan.ingest.videos import load_videos

    qt = s.eval.qwen_tuning
    entries = load_videos(s, "dev")
    sp = make_split([(x.video_id, x.category) for x in entries], qt.n_tuning, qt.min_normal_tuning, qt.seed)
    cat = {x.video_id: x.category for x in entries}
    ev, _ = load_events(s)
    cnt = {r["video_id"]: (r["n"], r["a"]) for r in ev.group_by("video_id").agg(
        pl.len().alias("n"), (pl.col("label") == "anomaly").sum().alias("a")).iter_rows(named=True)}
    doc = {"version": qt.split_version, "created": datetime.date.today().isoformat(), "seed": qt.seed,
           "rule": f"{qt.min_normal_tuning} normal videos + one video from each of {qt.n_tuning - qt.min_normal_tuning} "
                   "randomly drawn anomaly categories (seeded); the rest of dev is the check set",
           "script": "anveshan.eval.qwen_tuning split",
           **{k: [{"video_id": v, "category": cat[v], "events": cnt.get(v, (0, 0))[0],
                   "anomaly_events": cnt.get(v, (0, 0))[1]} for v in sp[k]] for k in ("tuning", "check")}}
    p = split_path(s)
    if p.exists():
        old = json.loads(p.read_text())
        if {k: old[k] for k in ("tuning", "check")} != {k: doc[k] for k in ("tuning", "check")}:
            raise SystemExit(f"{p} exists with a different split; it is immutable (make a new version)")
        print(f"{p} exists and matches")
    else:
        write_json(doc, p)
        print(f"wrote {p}")
    for k in ("tuning", "check"):
        rows = doc[k]
        print(f"\n{k}: {len(rows)} videos, {sum(r['events'] for r in rows)} events, "
              f"{sum(r['anomaly_events'] for r in rows)} anomaly events, "
              f"{len({r['category'] for r in rows if r['category'] != NORMAL})} anomaly categories")
        for r in rows:
            print(f"  {r['video_id']:<26} {r['category']:<14} events {r['events']:>3}  anomaly {r['anomaly_events']}")
    return 0


def cmd_session(s: Settings, args) -> int:
    root = session_root(s)
    existing = sorted(p for p in root.glob("????-??-??_????") if p.is_dir())
    if existing and not args.new:
        print(existing[-1])
        return 0
    d = root / datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    d.mkdir(parents=True, exist_ok=False)
    print(d)
    return 0


def videos_of(s: Settings, e: dict) -> list[str]:
    sp = load_split(s)
    return [r["video_id"] for r in sp[e["videos"]]]


def noise_floor(s: Settings) -> dict | None:
    p = current_session(s) / "noise.json"
    return json.loads(p.read_text()) if p.exists() else None


def cmd_run(s: Settings, args) -> int:
    from anveshan.caption.clients import ModelUnavailable
    from anveshan.ingest.runlog import git_info

    e = load_experiment(s, args.experiment)
    st = resolve_settings(e["name"], lambda n: load_experiment(s, n), stage2_settings(s))
    out = experiment_dir(s, e)
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out / "run.log")
    vids = videos_of(s, e)
    if e["videos"] == "check" and not args.check_ok:
        raise SystemExit("check videos are captioned only in the final confirmation: pass --check-ok")
    (out / "config.yaml").write_text(e["_path"].read_text())
    est = estimate(s, e, st, vids, out)
    log.info("estimate: %s", json.dumps(est))
    if e["source"] == "caption":
        if e["model"] == "qwen":
            from anveshan.caption.clients import QwenVllmClient

            max_len = asyncio.run(QwenVllmClient(s.captioning).check())["max_model_len"]
            if est["needs_model_len"] > max_len:
                write_json({"skipped": "doesn't fit max model length", "max_model_len": max_len, **est},
                           out / "skipped.json")
                log.error("skipped: needs ~%d tokens, max model length %d", est["needs_model_len"], max_len)
                return 3
        try:
            cap = asyncio.run(caption(s, e, st, vids, out))
        except ModelUnavailable as ex:
            log.error("%s", ex)
            return 2
    else:
        cap = stage2_tables(s, e, vids, out)
    prompt_file = ROOT / "docs" / "prompts" / f"caption_v{st['prompt_version']}.md"
    man = {"experiment": e["name"], "round": e.get("round"), "model": e["model"], "source": e["source"],
           "videos": e["videos"], "n_videos": len(vids), "split": str(split_path(s).relative_to(ROOT)),
           "split_sha256": hashlib.sha256(split_path(s).read_bytes()).hexdigest(),
           "git": git_info(), "settings": st, "settings_hash": settings_hash(e["model"], st),
           "base": e.get("base"), "change": e.get("change"), "compare_to": e.get("compare_to"),
           "prompt_file": str(prompt_file.relative_to(ROOT)),
           "prompt_sha256": hashlib.sha256(prompt_file.read_bytes()).hexdigest(),
           "playback_fps": playback_fps(st["sample_fps"], s.captioning.qwen.server_video_fps),
           "judge": {"model": s.judge.selected, "prompt_version": s.judge.prompt_version, "effort": s.judge.effort,
                     "max_tokens": s.judge.max_tokens, "run_tag": e["judge_run_tag"]},
           "captioning": cap, "borrowed_from": e.get("borrowed_from")}
    write_json(man, out / "manifest.json")
    m = score(s, e["name"], out, vids, *caption_tables(s, e, out, vids), e["judge_run_tag"])
    log.info("recall %.3f (%d/%d) | events/window %.2f | flagged %d/%d | anomaly recall %.3f | failed %d | judge $%.3f",
             m["caption_recall"], m["described"], m["events"], m["events_per_window"], m["flagged_windows"],
             m["quiet_windows"], m["anomaly_event_recall"], m["failed"], m["judge"]["cost_usd"])
    if e.get("compare_to"):
        inc = load_experiment(s, e["compare_to"])
        cmp_ = compare(s, out, experiment_dir(s, inc), e["name"], inc["name"])
        nf = noise_floor(s)
        if nf is not None and e.get("round") not in (None, "r0") and e["videos"] == "tuning":
            im = json.loads((experiment_dir(s, inc) / "metrics.json").read_text())
            cmp_["keep"] = keep_decision(im, m, nf["noise"]["caption_recall"], s.eval.qwen_tuning.keep_rule)
        write_json(cmp_, out / "comparison.json")
        b = cmp_["bootstrap"]["caption_recall"]
        log.info("vs %s: recall %+.3f [%+.3f, %+.3f], win/loss %d/%d%s", inc["name"], b["diff"], b["ci_low"],
                 b["ci_high"], cmp_["win_loss"]["a_only"], cmp_["win_loss"]["b_only"],
                 f" | keep: {cmp_['keep']['keep']} ({cmp_['keep']['decided_by']})" if "keep" in cmp_ else "")
    return 0


def cmd_noise(s: Settings, args) -> int:
    sess = current_session(s)
    base, rerun, jrep = (sess / n for n in ("r0_v1-baseline", "r0_v1-rerun", "r0_judge-repeat"))
    mb, mr = (json.loads((d / "metrics.json").read_text()) for d in (base, rerun))
    noise = {k: abs(mr[k] - mb[k]) for k in DECISION}
    noise["flagged_windows"] = abs(mr["flagged_windows"] - mb["flagged_windows"])
    jb = pl.read_parquet(base / "judge_results.parquet").filter(pl.col("judged") & pl.col("judge_ok"))
    jr = pl.read_parquet(jrep / "judge_results.parquet").filter(pl.col("judged") & pl.col("judge_ok"))
    j = jb.select("event_id", pl.col("described").alias("a")).join(
        jr.select("event_id", pl.col("described").alias("b")), on="event_id")
    flips = j.filter(pl.col("a") != pl.col("b"))
    mj = json.loads((jrep / "metrics.json").read_text())
    rule = s.eval.qwen_tuning.keep_rule
    th = thresholds(noise["caption_recall"], rule)
    doc = {"baseline": {k: mb[k] for k in (*DECISION, "flagged_windows", "quiet_windows", "described", "events")},
           "rerun": {k: mr[k] for k in (*DECISION, "flagged_windows", "quiet_windows", "described", "events")},
           "noise": noise,
           "judge_repeat": {"judged_both": j.height, "flipped": flips.height,
                            "flip_share": flips.height / j.height if j.height else None,
                            "flipped_events": flips["event_id"].to_list(),
                            "recall": mj["caption_recall"], "recall_diff_vs_baseline": mj["caption_recall"] - mb["caption_recall"]},
           "thresholds": th, "rule": rule.model_dump(),
           "reachable": th["recall_gain_min"] < 1 - mb["caption_recall"],
           "stage2_vs_rerun_ops": {k: (mb.get(k), mr.get(k)) for k in ("validity_rate", "failed", "retries",
                                                                       "prompt_tokens_mean", "output_tokens_mean")}}
    write_json(doc, sess / "noise.json")
    print(json.dumps(doc, indent=1))
    return 0


def cmd_round(s: Settings, args) -> int:
    sess = current_session(s)
    exps = [load_experiment(s, p.stem) for p in sorted(s.eval.qwen_tuning.experiments_dir.glob("*.yaml"))]
    exps = [e for e in exps if e.get("round") == args.round and e["videos"] == "tuning" and e["model"] == "qwen"]
    if not exps:
        raise SystemExit(f"no experiments in round {args.round}")
    incs = {e["compare_to"] for e in exps}
    if len(incs) != 1:
        raise SystemExit(f"round {args.round} compares against several incumbents: {incs}")
    inc = incs.pop()
    decisions, recall, skipped = {}, {}, []
    for e in exps:
        d = sess / e["name"]
        if (d / "skipped.json").exists():
            skipped.append(e["name"])
            continue
        c = json.loads((d / "comparison.json").read_text())
        decisions[e["name"]] = c["keep"]
        recall[e["name"]] = json.loads((d / "metrics.json").read_text())["caption_recall"]
    win = round_winner(inc, decisions, recall)
    doc = {"round": args.round, "incumbent": inc, "decisions": decisions, "skipped": skipped, "winner": win}
    write_json(doc, sess / f"round_{args.round}.json")
    print(json.dumps(doc, indent=1))
    return 0


def cmd_compare(s: Settings, args) -> int:
    a, b = load_experiment(s, args.a), load_experiment(s, args.b)
    c = compare(s, experiment_dir(s, a), experiment_dir(s, b), a["name"], b["name"])
    write_json(c, current_session(s) / f"compare_{a['name']}__vs__{b['name']}.json")
    print(json.dumps({k: c[k] for k in ("a", "b", "videos", "bootstrap", "win_loss")}, indent=1))
    return 0


def _f(x, d=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def settings_text(st: dict) -> str:
    """Every setting of an experiment on one line, e.g. `prompt v2, 2 fps, 2x, max_events 5, ...`."""
    sampling = ", ".join(f"{k} {v}" for k, v in sorted(st["sampling"].items())) or "model defaults"
    return (f"prompt v{st['prompt_version']}, {st['sample_fps']:g} fps, {st['scale']:g}x, "
            f"max_events {st['max_events']}, max_tokens {st['max_tokens']}, seed {st['run_seed']}, "
            f"sampling: {sampling}")


def cmd_table(s: Settings, args) -> int:
    """One row per experiment (incl. skipped ones), in config order."""
    rows = []
    for p in sorted(s.eval.qwen_tuning.experiments_dir.glob("*.yaml"), key=lambda p: p.stem):
        e = load_experiment(s, p.stem)
        d = experiment_dir(s, e)
        if not d.exists():
            continue
        if (d / "skipped.json").exists():
            rows.append({"name": e["name"], "change": json.dumps(e.get("change")), "vs": e.get("compare_to") or "—",
                         "verdict": "skipped (doesn't fit max model length)"})
            continue
        if not (d / "metrics.json").exists():
            continue
        m = json.loads((d / "metrics.json").read_text())
        man = json.loads((d / "manifest.json").read_text())
        c = json.loads((d / "comparison.json").read_text()) if (d / "comparison.json").exists() else None
        b = c["bootstrap"]["caption_recall"] if c else None
        k = c.get("keep") if c else None
        gpu = man["captioning"].get("gpu_s_per_footage_hour")
        st = man["settings"]
        recorded = man["captioning"].get("cache_tag")
        folder = cache_folder(s, e, st)
        if recorded and folder.rsplit("/", 1)[-1] != recorded:
            log.warning("%s: cache folder %s != recorded cache_tag %s", e["name"], folder, recorded)
        rows.append({
            "name": e["name"], "model": e["model"], "videos": e["videos"],
            "settings": settings_text(st), "cache": f"`{folder}`",
            "change": json.dumps(e.get("change")) if e.get("change") else "—", "vs": e.get("compare_to") or "—",
            "recall": f"{_f(m['caption_recall'])} ({m['described']}/{m['events']})",
            "d_recall": f"{b['diff']:+.3f} [{b['ci_low']:+.3f}, {b['ci_high']:+.3f}]" if b else "—",
            "epw": _f(m["events_per_window"], 2),
            "halluc": f"{m['flagged_windows']}/{m['quiet_windows']} ({_f(m['hallucination_proxy'])})",
            "anom_recall": f"{_f(m['anomaly_event_recall'])} ({m['anomaly_events_hit']}/{m['anomaly_events']})",
            "normal_fa": _f(m["normal_false_alarm_seconds_per_hour"], 0),
            "validity": f"{_f(m['validity_rate'])} / {m['retries']} / {man['captioning']['attempts_max_tokens']}+"
                        f"{man['captioning']['attempts_whitespace_loop']}",
            "gpu": _f(gpu, 0) if gpu else "—",
            "win_loss": f"+{c['win_loss']['a_only']} / -{c['win_loss']['b_only']}" if c else "—",
            "verdict": (("kept" if k["keep"] else "rejected") + f" ({k['decided_by']})") if k else "—",
        })
    cols = [("name", "Experiment"), ("change", "What changed"), ("settings", "Full settings"),
            ("cache", "Cache folder (under paths.captions)"), ("vs", "Compared with"), ("recall", "Caption recall"),
            ("d_recall", "Δ recall vs incumbent [95% CI]"), ("epw", "Events/window"),
            ("halluc", "Hallucination flagged/quiet (%)"), ("anom_recall", "Anomaly-event recall"),
            ("normal_fa", "Normal FA s/h"), ("validity", "Validity / retries / cap+loop attempts"),
            ("gpu", "GPU s per footage h"), ("win_loss", "Events won/lost vs incumbent"), ("verdict", "Keep rule")]
    lines = ["| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "—")) for k, _ in cols) + " |")
    text = "\n".join(lines) + "\n"
    (current_session(s) / "all_experiments.md").write_text(text)
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.qwen_tuning", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("split")
    p = sub.add_parser("session")
    p.add_argument("--new", action="store_true", help="start a new session even if one exists")
    p = sub.add_parser("run")
    p.add_argument("experiment")
    p.add_argument("--check-ok", action="store_true", help="allow the check videos (final confirmation only)")
    sub.add_parser("noise")
    p = sub.add_parser("round")
    p.add_argument("round")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    sub.add_parser("table")
    a = ap.parse_args(argv)
    s = load_settings()
    if s.eval.qwen_tuning is None or s.captioning is None or s.judge is None or s.eval.caption_metrics is None:
        raise SystemExit("config needs eval.qwen_tuning, eval.caption_metrics, captioning and judge")
    if a.cmd != "run":
        setup_logging()
    return {"split": cmd_split, "session": cmd_session, "run": cmd_run, "noise": cmd_noise, "round": cmd_round,
            "compare": cmd_compare, "table": cmd_table}[a.cmd](s, a)


if __name__ == "__main__":
    sys.exit(main())
