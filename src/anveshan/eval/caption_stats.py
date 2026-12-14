"""Pure helpers for Stage 3b caption metrics (anveshan.eval.caption_metrics): interval arithmetic,
the quiet-window and person rules, ratio metrics and the paired bootstrap over videos.

Kept free of I/O so each rule has a small test (tests/test_caption_metrics.py).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

# ---------------------------------------------------------------- intervals


def merge_intervals(iv: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Union of [start, end) intervals as sorted, non-overlapping intervals (touching ones merge)."""
    out: list[list[float]] = []
    for s, e in sorted((float(a), float(b)) for a, b in iv if b > a):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def union_seconds(iv: Sequence[tuple[float, float]]) -> float:
    """Seconds covered by at least one interval: overlapping 8/6 windows count once.
    Example: flagged windows [0, 8) and [6, 14) cover 14 s, not 16 s."""
    return sum(e - s for s, e in merge_intervals(iv))


def intersect_seconds(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> float:
    """Seconds covered by both unions."""
    total, A, B = 0.0, merge_intervals(a), merge_intervals(b)
    i = j = 0
    while i < len(A) and j < len(B):
        lo, hi = max(A[i][0], B[j][0]), min(A[i][1], B[j][1])
        total += max(0.0, hi - lo)
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return total


# ---------------------------------------------------------------- Part C rules


def is_quiet(person_max_conf: float | None, motion: float | None, person_min_conf: float,
             motion_threshold: float) -> bool:
    """Quiet window: no `person` detection with conf >= person_min_conf in any sampled frame, and
    the motion gate would skip it (its test is motion > threshold; a null statistic never passes).
    person_max_conf: highest person confidence over the window's frames (None = no person at all)."""
    no_person = person_max_conf is None or person_max_conf < person_min_conf
    gate_skips = motion is None or not (motion > motion_threshold)
    return no_person and gate_skips


def person_pattern(words: Sequence[str]) -> re.Pattern:
    """Whole-word, case-insensitive match of any word ('man' matches 'a man in red', not 'mannequin')."""
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b",
                      re.IGNORECASE)


def flags_person(events: Sequence[dict], pat: re.Pattern) -> bool:
    """A caption claims a person doing something: `who` refers to a person and `action` is non-empty."""
    return any(pat.search(e.get("who") or "") and (e.get("action") or "").strip() for e in events)


# ---------------------------------------------------------------- ratios and bootstrap


def ratio(num: float, den: float) -> float:
    return num / den if den else float("nan")


def paired_bootstrap(videos: Sequence[str], stat: Callable[[str, list[str]], float], n: int, seed: int,
                     models: tuple[str, str] = ("qwen", "gemini")) -> dict:
    """Difference stat(models[0]) - stat(models[1]) with a 95% percentile CI.

    Each resample draws len(videos) videos with replacement (a video drawn twice counts twice) and
    computes both models on that SAME draw, so per-video difficulty cancels out of the difference.
    stat(model, video_list) must return the metric for that model over those videos.
    Returns the point difference (all videos once), the CI, and the resample indices (for tests).
    """
    rng = np.random.default_rng(seed)
    vids = list(videos)
    idx = rng.integers(0, len(vids), size=(n, len(vids)))
    a, b = models
    point = stat(a, vids) - stat(b, vids)
    diffs = []
    for row in idx:
        sample = [vids[i] for i in row]
        diffs.append(stat(a, sample) - stat(b, sample))
    d = np.array(diffs, dtype=float)
    ok = d[~np.isnan(d)]
    lo, hi = (np.percentile(ok, [2.5, 97.5]) if ok.size else (float("nan"), float("nan")))
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "valid_resamples": int(ok.size),
            "indices": idx}
