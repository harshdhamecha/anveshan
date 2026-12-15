"""Pure metric functions for the gate evaluation (no file I/O, no plotting).

Vocabulary:
- event: one UCA (timestamp, sentence) pair, an interval [start, end] in seconds.
- kept windows: windows with keep == True after anveshan.ingest.gate.select_windows.
- covered seconds: length of the event's intersection with the *union* of kept windows.
- coverage: covered seconds / event duration, in [0, 1].
"""

import itertools

import numpy as np
import polars as pl

EPS = 1e-9  # float tolerance: window grids are built as i * stride, which accumulates rounding error

# Simpler gates win ties in best_at_target: fewer moving parts to tune and explain.
MODE_ORDER = {"none": 0, "motion": 1, "detector": 2, "motion_and_detector": 3, "track": 4}


# ---------------------------------------------------------------- intervals and coverage


def union_intervals(starts, ends) -> np.ndarray:
    """Merge intervals into a sorted list of disjoint [a, b] rows (shape (n, 2)).

    Overlapping or touching windows become one interval, so seconds seen by two overlapping
    kept windows are counted once when we measure coverage.
    """
    s = np.asarray(starts, dtype=float)
    e = np.asarray(ends, dtype=float)
    if s.size == 0:
        return np.empty((0, 2))
    order = np.argsort(s, kind="stable")
    merged: list[list[float]] = []
    for a, b in zip(s[order], e[order]):
        if merged and a <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return np.asarray(merged)


def covered_seconds(start: float, end: float, union: np.ndarray) -> float:
    """Total length of [start, end] ∩ union (union from union_intervals: disjoint intervals)."""
    if union.size == 0 or end <= start:
        return 0.0
    overlap = np.minimum(union[:, 1], end) - np.maximum(union[:, 0], start)
    return float(np.clip(overlap, 0.0, None).sum())


def coverage_table(events: pl.DataFrame, kept: pl.DataFrame) -> pl.DataFrame:
    """Add `covered` (s) and `coverage` (0..1) to `events`.

    events: video_id, start, end, duration (already clipped to the video). kept: video_id, start,
    end of the kept windows only. Unions are built per video, so windows of one video never cover
    another video's events.
    """
    unions = {
        vid: union_intervals(g["start"].to_numpy(), g["end"].to_numpy())
        for (vid,), g in kept.group_by("video_id")
    }
    empty = np.empty((0, 2))
    covered = [
        covered_seconds(s, e, unions.get(v, empty))
        for v, s, e in events.select("video_id", "start", "end").iter_rows()
    ]
    out = events.with_columns(pl.Series("covered", covered, dtype=pl.Float64))
    # clip guards against float error making coverage 1.0000000001
    return out.with_columns((pl.col("covered") / pl.col("duration")).clip(0.0, 1.0).alias("coverage"))


# ---------------------------------------------------------------- recall


def recall_stats(covered, duration, tau: float, full_tol_s: float) -> dict:
    """Event-level recall numbers (pooled over the given events).

    recall      share with coverage >= tau (exactly tau counts as found)
    recall_any  share with any covered second (coverage > 0)
    recall_full share covered completely, allowing full_tol_s uncovered seconds of float error
    lost_rate   share with nothing covered: no caption can ever describe these events later
    """
    c = np.asarray(covered, dtype=float)
    d = np.asarray(duration, dtype=float)
    n = c.size
    if n == 0:
        return {"events": 0, "recall": None, "recall_any": None, "recall_full": None, "lost_rate": None}
    cov = c / d
    found = cov >= tau - EPS
    any_ = c > EPS
    full = (d - c) <= full_tol_s + EPS
    return {
        "events": n,
        "recall": float(found.mean()),
        "recall_any": float(any_.mean()),
        "recall_full": float(full.mean()),
        "lost_rate": float((~any_).mean()),
    }


def macro_recall(events: pl.DataFrame, tau: float, by: str = "category") -> float | None:
    """Mean of per-group recall@tau, so a category with many events doesn't dominate."""
    if events.height == 0:
        return None
    per = events.group_by(by).agg((pl.col("coverage") >= tau - EPS).mean().alias("r"))
    return float(per["r"].mean())


# ---------------------------------------------------------------- cost


def skip_rate(kept: int, total: int) -> float | None:
    """1 - kept/total. Pooled: pass counts summed over all videos (not a mean of per-video rates)."""
    return None if total == 0 else 1.0 - kept / total


def kept_seconds(starts, ends, keep) -> float:
    """Sum of kept window lengths, overlap counted twice: roughly what the vision model processes.

    Unlike skip rate, this is comparable across grids with different window lengths.
    """
    s, e, k = (np.asarray(x) for x in (starts, ends, keep))
    return float((e - s)[k.astype(bool)].sum())


# ---------------------------------------------------------------- best setting at a target


def best_at_target(settings: pl.DataFrame, targets, variant_cols=("grid", "detector_model"),
                   recall_col: str = "recall") -> pl.DataFrame:
    """For each variant and target T: the setting with the highest skip rate among recall >= T.

    Ties: higher recall, then simpler mode (none < motion < detector < motion_and_detector), then
    setting_id (only for a deterministic answer). A variant with no qualifying setting gets one
    row with setting_id null and note "no setting reaches T".
    settings needs: *variant_cols, setting_id, mode, skip_rate, <recall_col>.
    """
    rows = []
    ranked = settings.with_columns(
        pl.col("mode").replace_strict(MODE_ORDER, return_dtype=pl.Int32).alias("_mode_rank")
    )
    for key, g in ranked.group_by(list(variant_cols), maintain_order=True):
        base = dict(zip(variant_cols, key))
        for t in targets:
            ok = g.filter(pl.col(recall_col) >= t - EPS).sort(
                ["skip_rate", recall_col, "_mode_rank", "setting_id"],
                descending=[True, True, False, False],
            )
            if ok.height:
                best = ok.row(0, named=True)
                best.pop("_mode_rank")
                rows.append({**best, **base, "target": t, "note": ""})
            else:
                rows.append({**base, "target": t, "setting_id": None, "note": f"no setting reaches {t}"})
    return pl.DataFrame(rows, infer_schema_length=None)


# ---------------------------------------------------------------- debugging helpers


def best_overlap_window(start: float, end: float, w_starts, w_ends) -> int | None:
    """Position of the window with the largest overlap with [start, end] (earliest on ties).

    None if no window overlaps at all (e.g. an event in a tail the grid dropped).
    """
    s = np.asarray(w_starts, dtype=float)
    e = np.asarray(w_ends, dtype=float)
    if s.size == 0:
        return None
    overlap = np.minimum(e, end) - np.maximum(s, start)
    i = int(np.argmax(overlap))
    return i if overlap[i] > EPS else None


def duration_bucket(d: float, edges) -> str:
    """Label '<2s', '2-8s' or '>8s' for edges [2, 8]: "under 2 s", "2 to 8 s", "over 8 s".

    So 2.0 and 8.0 both fall in '2-8s' (UCA durations are often whole seconds; 8.0 is the median).
    """
    edges = list(edges)
    if not edges:
        return "all"
    if d < edges[0]:
        return f"<{edges[0]:g}s"
    for lo, hi in itertools.pairwise(edges):
        if d <= hi:
            return f"{lo:g}-{hi:g}s"
    return f">{edges[-1]:g}s"


def duration_bucket_labels(edges) -> list[str]:
    edges = list(edges)
    if not edges:
        return ["all"]
    return ([f"<{edges[0]:g}s"] + [f"{lo:g}-{hi:g}s" for lo, hi in itertools.pairwise(edges)]
            + [f">{edges[-1]:g}s"])
