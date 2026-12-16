"""Turn per-window cache records into tables and operational numbers.

events.parquet: one row per event, with the whole-window interval and the phase interval (a third
of the window): the retrieval eval will later compare the two. windows.parquet: one row per
window incl. zero-event and failed ones, so "no events" is distinguishable from "failed".
Both are one table per split; a run over some videos replaces only those videos' rows (merge_split_table).
"""

import difflib
import re

import numpy as np
import polars as pl

from anveshan.caption.schema import PHASES, phase_interval

DUP_RATIO = 0.9  # difflib ratio at/above which two normalised action texts count as near-identical

EVENT_SCHEMA = {
    "video_id": pl.String, "window_idx": pl.Int32, "event_idx": pl.Int32,
    "window_start": pl.Float64, "window_end": pl.Float64, "phase": pl.String,
    "event_start": pl.Float64, "event_end": pl.Float64,
    "who": pl.String, "action": pl.String, "objects": pl.List(pl.String), "where": pl.String,
    "anomaly": pl.Boolean, "is_duplicate": pl.Boolean,
}
WINDOW_SCHEMA = {
    "video_id": pl.String, "window_idx": pl.Int32, "start": pl.Float64, "end": pl.Float64,
    "status": pl.String, "scene": pl.String, "n_events": pl.Int32, "any_anomaly": pl.Boolean,
    "n_duplicates": pl.Int32, "valid_first_try": pl.Boolean, "retries": pl.Int32, "error": pl.String,
    "prompt_tokens": pl.Int64, "output_tokens": pl.Int64, "thinking_tokens": pl.Int64,
    "latency_s": pl.Float64, "frames_sent": pl.Int32,
}


def normalise(text: str) -> str:
    t = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def duplicate_flags(actions: list[str], ratio: float = DUP_RATIO) -> list[bool]:
    """True for each action that repeats (identically or near-identically) an earlier one."""
    norm = [normalise(a) for a in actions]
    flags = []
    for i, a in enumerate(norm):
        flags.append(any(a == b or difflib.SequenceMatcher(None, a, b).ratio() >= ratio for b in norm[:i]))
    return flags


def build_tables(records: list[dict]) -> tuple[pl.DataFrame, pl.DataFrame]:
    ev_rows, win_rows = [], []
    for r in sorted(records, key=lambda r: (r["video_id"], r["window_idx"])):
        res = r.get("result") or {}
        events = res.get("events", []) if r["status"] == "ok" else []
        dups = duplicate_flags([e["action"] for e in events])
        for i, (e, d) in enumerate(zip(events, dups, strict=True)):
            s, t = phase_interval(r["start"], r["end"], e["phase"])
            ev_rows.append({"video_id": r["video_id"], "window_idx": r["window_idx"], "event_idx": i,
                            "window_start": r["start"], "window_end": r["end"], "phase": e["phase"],
                            "event_start": s, "event_end": t, "who": e["who"], "action": e["action"],
                            "objects": e["objects"], "where": e["where"], "anomaly": e["anomaly"],
                            "is_duplicate": d})
        win_rows.append({
            "video_id": r["video_id"], "window_idx": r["window_idx"], "start": r["start"], "end": r["end"],
            "status": r["status"], "scene": res.get("scene"),
            "n_events": len(events) if r["status"] == "ok" else None,
            "any_anomaly": any(e["anomaly"] for e in events) if r["status"] == "ok" else None,
            "n_duplicates": sum(dups), "valid_first_try": r["valid_first_try"], "retries": r["retries"],
            "error": r["error"], "prompt_tokens": r["prompt_tokens"], "output_tokens": r["output_tokens"],
            "thinking_tokens": r["thinking_tokens"], "latency_s": r["latency_s"],
            "frames_sent": r["frames_sent"],
        })
    return pl.DataFrame(ev_rows, schema=EVENT_SCHEMA), pl.DataFrame(win_rows, schema=WINDOW_SCHEMA)


def _pct(s: pl.Series, q: float) -> float | None:
    s = s.drop_nulls()
    return round(float(np.percentile(s.to_numpy(), q)), 1) if s.len() else None


def ops_summary(events: pl.DataFrame, windows: pl.DataFrame, *, model_tag: str, grid: str,
                footage_s: float, wall_s: float | None, called_footage_s: float,
                price_in: float | None = None, price_out: float | None = None) -> dict:
    """One row of ops_summary.csv. wall_s / called_footage_s: only windows actually called this run
    count towards speed (cache hits cost no time)."""
    ok = windows.filter(pl.col("status") == "ok")
    n = windows.height
    row = {
        "model": model_tag, "grid": grid, "windows": n,
        "valid_first_try": int(windows["valid_first_try"].sum()),
        "valid_after_retry": int(((windows["status"] == "ok") & ~windows["valid_first_try"]).sum()),
        "failed": int((windows["status"] != "ok").sum()),
        "events_per_window_mean": round(float(ok["n_events"].mean()), 2) if ok.height else None,
        "events_per_window_dist": " ".join(
            f"{k}:{v}" for k, v in sorted(ok["n_events"].value_counts().iter_rows())),
        "share_zero_events": round(float((ok["n_events"] == 0).mean()), 3) if ok.height else None,
        "share_any_anomaly": round(float(ok["any_anomaly"].mean()), 3) if ok.height else None,
        "duplicate_rate": round(float(events["is_duplicate"].mean()), 3) if events.height else 0.0,
        "windows_with_duplicates": int((windows["n_duplicates"] > 0).sum()),
    }
    for c in ("prompt_tokens", "output_tokens", "thinking_tokens"):
        s = windows[c]
        row[f"{c}_mean"] = round(float(s.mean()), 1) if s.drop_nulls().len() else None
        row[f"{c}_p50"], row[f"{c}_p99"] = _pct(s, 50), _pct(s, 99)
    for p in PHASES:
        row[f"phase_{p}"] = round(float((events["phase"] == p).mean()), 3) if events.height else None
    row["latency_p50_s"], row["latency_p99_s"] = _pct(windows["latency_s"], 50), _pct(windows["latency_s"], 99)
    row["wall_s_per_footage_hour"] = (round(wall_s / (called_footage_s / 3600), 1)
                                      if wall_s and called_footage_s else None)
    row["footage_hours"] = round(footage_s / 3600, 3)
    if price_in is not None:
        tin = float(windows["prompt_tokens"].fill_null(0).sum())
        tout = float(windows["output_tokens"].fill_null(0).sum() + windows["thinking_tokens"].fill_null(0).sum())
        cost = (tin * price_in + tout * price_out) / 1e6
        row["cost_usd"] = round(cost, 4)
        row["cost_usd_per_footage_hour"] = round(cost / (footage_s / 3600), 3) if footage_s else None
    return row


def merge_split_table(old: pl.DataFrame | None, new: pl.DataFrame, video_ids, keys: list[str]) -> pl.DataFrame:
    """The split table after a run over `video_ids`: their old rows are replaced by `new` (also when
    `new` has no rows for one of them), every other video's rows are kept. Sorted by `keys`."""
    if old is None:
        return new.sort(keys)
    kept = old.filter(~pl.col("video_id").is_in(list(video_ids)))
    return pl.concat([kept, new], how="vertical").sort(keys)
