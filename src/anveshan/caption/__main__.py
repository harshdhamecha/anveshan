"""Stage 2 CLI: caption windows with one model.

    uv run python -m anveshan.caption --model qwen   --split dev [--window 8 --stride 6] [--gate none|config]
                                      [--videos ID ...] [--limit N] [--force]
    uv run python -m anveshan.caption --model gemini --split dev [--yes]

Qwen (GPU, local vLLM) and Gemini (network) can run at the same time in two terminals: caption
caches and run folders are per model tag, and the shared model-input clips are written
atomically and content-checked, so the two never clash.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import polars as pl

from anveshan.caption.cache import cache_path, key_inputs, tables_dir
from anveshan.caption.clients import GeminiClient, ModelUnavailable, make_client
from anveshan.caption.clips import Window, build_model_clips, model_clip_paths
from anveshan.caption.consolidate import build_tables, merge_split_table, ops_summary
from anveshan.caption.prompt import load_prompt
from anveshan.caption.runner import Job, run_jobs
from anveshan.config import load_settings
from anveshan.ingest.gate import gate_input, select_windows
from anveshan.ingest.runlog import (
    git_info,
    grid_tag,
    newest_run,
    package_versions,
    run_folder,
    start_run,
    video_dir,
    write_json_atomic,
    write_parquet_atomic,
)
from anveshan.ingest.videos import load_videos, video_list_path
from anveshan.ingest.windows import windows_filename

log = logging.getLogger("anveshan.caption")
PACKAGES = ("openai", "google-genai", "av", "numpy", "polars", "pydantic")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Caption time windows with a vision-language model.")
    ap.add_argument("--model", required=True, choices=["qwen", "gemini"])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--allow-test", action="store_true", help="required to caption the test split")
    ap.add_argument("--window", type=float, help="window length W (default: captioning.grid)")
    ap.add_argument("--stride", type=float, help="stride S (default: captioning.grid)")
    ap.add_argument("--gate", default="none", choices=["none", "config"],
                    help="none: every window (dev default); config: only windows the `gate:` block keeps")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--limit", type=int, help="only the first N windows of each video (quick checks)")
    ap.add_argument("--force", action="store_true", help="ignore cached captions and clips")
    ap.add_argument("--yes", action="store_true", help="confirm a Gemini run above the cost threshold")
    return ap.parse_args(argv)


def load_windows(s, entries, length, stride, gate_mode, limit):
    model = s.captioning.windows_from
    frames, missing, durations = [], [], {}
    for e in entries:
        p = video_dir(s, e.video_id, model) / windows_filename(length, stride)
        if not p.exists():
            missing.append(e.video_id)
            continue
        df = pl.read_parquet(p)
        if limit:
            df = df.head(limit).with_columns(pl.lit(False).alias("_last"))
        else:
            df = df.with_columns((pl.col("window_idx") == pl.col("window_idx").max()).alias("_last"))
        frames.append(df)
        durations[e.video_id] = json.loads((video_dir(s, e.video_id, model) / "meta.json").read_text())["duration"]
    if missing:
        raise SystemExit(f"no {windows_filename(length, stride)} for {missing} under {s.paths.perception}; "
                         "run `python -m anveshan.ingest.windows --window W --stride S` first")
    windows = pl.concat(frames)
    total = windows.height
    if gate_mode == "config":
        ready = gate_input(windows, s.gate, lambda v: video_dir(s, v, model))
        windows = select_windows(ready, s.gate).filter("keep").drop("track_activity", "trk_min_conf", strict=False)
    return windows, total, durations


async def estimate_gemini_tokens(client: GeminiClient, job) -> int | None:
    """Prompt tokens for one window via the API's count_tokens (free), or None if unavailable."""
    T = client.T
    try:
        r = await client.client.aio.models.count_tokens(
            model=client.model_id,
            contents=[T.Content(role="user", parts=[
                T.Part(inline_data=T.Blob(data=job.clip_path.read_bytes(), mime_type="video/mp4"),
                       video_metadata=T.VideoMetadata(fps=client.cfg.fps)),
                T.Part(text=job.system + "\n" + job.user)])],
        )
        return r.total_tokens
    except Exception as e:  # noqa: BLE001 - only used for the estimate
        log.warning("count_tokens failed (%s); falling back to the measured 63 tokens/frame", e)
        return None


async def main_async(args) -> int:
    s = load_settings()
    cfg = s.captioning
    if cfg is None:
        raise SystemExit("configs/default.yaml has no captioning: section")
    if args.split == "test" and not args.allow_test:
        raise SystemExit("refusing to caption the test split without --allow-test")
    if args.split == "test":
        log.warning("captioning the TEST split: results must not be used for tuning")
    if args.model == "qwen" and cfg.fps != cfg.qwen.server_video_fps:
        raise SystemExit(f"captioning.fps={cfg.fps} but the vLLM loader samples at "
                         f"{cfg.qwen.server_video_fps} fps: Qwen would not see the same frames as Gemini")
    W = args.window or cfg.grid.length_s
    S = args.stride or cfg.grid.stride_s
    grid = grid_tag(W, S)
    client = make_client(args.model, s)
    run_dir = start_run(s.paths.runs, caption_runs_folder(client.tag, grid, args.split), "captioning")
    for noisy in ("httpx", "httpx2", "google_genai"):  # one INFO line per request otherwise
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        server = await client.check()
    except ModelUnavailable as e:
        log.error("%s", e)
        return 2
    log.info("model %s (%s) ok: %s", client.tag, client.model_id, server)

    entries = load_videos(s, args.split, args.videos)
    windows, total, _durations = load_windows(s, entries, W, S, args.gate, args.limit)
    log.info("%d videos, %d windows (gate %s keeps %d)", len(entries), total, args.gate, windows.height)

    prompt_version, scale, interp = model_setup(cfg, args.model)
    prompt = load_prompt(prompt_version)
    log.info("prompt v%d, frames upscaled x%g", prompt_version, scale)
    req = client.request_settings()
    jobs = []
    t0 = time.monotonic()
    for e in entries:
        vw = windows.filter(pl.col("video_id") == e.video_id)
        ws = [Window(e.video_id, r["window_idx"], r["start"], r["end"], r["_last"])
              for r in vw.iter_rows(named=True)]
        metas = build_model_clips(e.path, ws, cfg.fps, cfg.clip_crf, s.paths.clips, grid, force=args.force,
                                  scale=scale, interp=interp)
        for w in ws:
            if w.window_idx not in metas:
                continue
            m = metas[w.window_idx]
            system, user = prompt.render(cfg.max_events, w.end - w.start)
            ki = key_inputs(m, client.model_id, prompt.version, prompt.sha256, cfg.max_events, req)
            jobs.append(Job(e.video_id, w.window_idx, w.start, w.end,
                            model_clip_paths(s.paths.clips, grid, cfg.fps, w, scale)[0], m, system, user, ki,
                            cache_path(s.paths.captions, client.tag, grid, args.split, e.video_id, w.window_idx)))
    log.info("model-input clips ready: %d (%.1fs)", len(jobs), time.monotonic() - t0)

    if isinstance(client, GeminiClient):
        n_frames = sum(j.clip_meta["n_frames"] for j in jobs)
        measured = await estimate_gemini_tokens(client, jobs[0]) if jobs else None
        per_frame = (measured / jobs[0].clip_meta["n_frames"]) if measured else 63 + 40
        tin = per_frame * n_frames
        tout = cfg.max_tokens * len(jobs)  # upper bound: every window uses the full output cap
        est = (tin * cfg.gemini.price_input_per_mtok + tout * cfg.gemini.price_output_per_mtok) / 1e6
        log.info("Gemini cost estimate (before cache hits): %d windows, ~%.0f input tokens/window "
                 "(count_tokens), output at the %d-token cap -> at most $%.2f",
                 len(jobs), tin / max(len(jobs), 1), cfg.max_tokens, est)
        if est > cfg.gemini.cost_confirm_usd and not args.yes:
            log.error("estimate $%.2f exceeds captioning.gemini.cost_confirm_usd=$%.2f; rerun with --yes",
                      est, cfg.gemini.cost_confirm_usd)
            return 3

    manifest = {
        "run_dir": str(run_dir), "argv": sys.argv[1:], "git": git_info(), "split": args.split,
        "model_tag": client.tag, "model_id": client.model_id, "server": server,
        "grid": {"length_s": W, "stride_s": S}, "gate": args.gate,
        "gate_settings": s.gate.model_dump() if args.gate == "config" else None,
        "prompt": {"version": prompt.version, "sha256": prompt.sha256},
        "request_settings": req, "captioning": cfg.model_dump(),
        "frames": {"scale": scale, "interp": interp if scale != 1 else None},
        "packages": package_versions(PACKAGES),
        "video_list": {"path": str(video_list_path()),
                       "sha256": hashlib.sha256(video_list_path().read_bytes()).hexdigest()},
        "videos": [e.video_id for e in entries], "windows_total": total, "windows_run": len(jobs),
    }
    write_json_atomic(manifest, run_dir / "manifest.json")
    if isinstance(client, GeminiClient):
        # any earlier run of this model, any grid or split
        prev = sorted((p for p in (s.paths.runs / "captions" / "models" / client.tag).glob("*/*/*/manifest.json")
                       if p.parent != run_dir), key=lambda p: p.parent.name)
        if prev:
            old = json.loads(prev[-1].read_text()).get("server", {}).get("gemini_version")
            if old and old != server.get("gemini_version"):
                log.warning("Gemini reports version %s; the previous run had %s", server.get("gemini_version"), old)

    t1 = time.monotonic()
    results = await run_jobs(client, jobs, client_concurrency(client, cfg), cfg.max_events, force=args.force)
    wall = time.monotonic() - t1
    records = [r for r, _ in results]

    events, wins = build_tables(records)
    out = tables_dir(s.paths.captions, client.tag, grid, args.split)
    out.mkdir(parents=True, exist_ok=True)
    ran = [e.video_id for e in entries]
    for name, df, keys in (("events", events, ["video_id", "window_idx", "event_idx"]),
                           ("windows", wins, ["video_id", "window_idx"])):
        p = out / f"{name}.parquet"
        old = pl.read_parquet(p) if p.exists() else None
        merged = merge_split_table(old, df, ran, keys)
        write_parquet_atomic(merged, p)  # the split's table: other videos' rows kept
        write_parquet_atomic(df, run_dir / f"{name}.parquet")  # this run's rows only
        if name == "windows":
            kept = 0 if old is None else old.filter(~pl.col("video_id").is_in(ran))["video_id"].n_unique()
            log.info("%s: %d videos from this run, %d kept from earlier runs", p, len(ran), kept)
    called = {(r["video_id"], r["window_idx"]) for r, hit in results if not hit}
    footage = covered_seconds([(j.video_id, j.start, j.end) for j in jobs])
    called_footage = covered_seconds([(j.video_id, j.start, j.end) for j in jobs
                                      if (j.video_id, j.window_idx) in called])
    g = cfg.gemini if isinstance(client, GeminiClient) else None
    row = ops_summary(events, wins, model_tag=client.tag, grid=f"{W:g}/{S:g}", footage_s=footage,
                      wall_s=wall if called else None, called_footage_s=called_footage,
                      price_in=g.price_input_per_mtok if g else None,
                      price_out=g.price_output_per_mtok if g else None)
    pl.DataFrame([row]).write_csv(run_dir / "ops_summary.csv")
    log.info("ops summary:\n%s", json.dumps(row, indent=1))
    log.info("tables: %s | run: %s", out, run_dir)
    return 0 if row["failed"] == 0 else 1


def covered_seconds(intervals: list[tuple[str, float, float]]) -> float:
    """Seconds of footage covered by windows (overlap counted once): the "hours of footage" that
    per-hour speed and cost refer to."""
    total = 0.0
    for v in {i[0] for i in intervals}:
        end_prev = float("-inf")
        for _, a, b in sorted(i for i in intervals if i[0] == v):
            total += max(0.0, b - max(a, end_prev))
            end_prev = max(end_prev, b)
    return total


def caption_runs_folder(tag: str, grid: str, split: str) -> str:
    """runs/captions/models/<tag>/<grid>/<split>/: the same shape as data/captions."""
    return run_folder("captions", "models", tag, grid, split)


def latest_caption_run(runs_dir: Path, tag: str, grid: str, split: str) -> Path | None:
    """The most recent captioning run of this model, grid and split (it wrote the split's tables)."""
    return newest_run(runs_dir / caption_runs_folder(tag, grid, split))


def model_setup(cfg, model: str) -> tuple[int, float, str]:
    """(prompt version, upscale factor, interpolation) for a model: Qwen may override the shared
    prompt version and upscale its frames (Stage 3c); Gemini uses the shared prompt at native size."""
    if model == "qwen":
        q = cfg.qwen
        return q.prompt_version or cfg.prompt_version, float(q.upscale), q.upscale_interpolation
    return cfg.prompt_version, 1.0, "cubic"


def client_concurrency(client, cfg) -> int:
    return cfg.gemini.concurrency if isinstance(client, GeminiClient) else cfg.qwen.concurrency


def main(argv=None) -> int:
    return asyncio.run(main_async(parse_args(argv)))


if __name__ == "__main__":
    sys.exit(main())
