"""Compare two harness runs on the same questions (Stage 7a tuning).

    uv run python -m anveshan.eval.compare_runs <run A> <run B>

Both runs answer the same questions, so they are compared question by question. The interval comes from
resampling whole videos (docs/concepts/judge-and-bootstrap.md): if it includes 0, the difference may be luck.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

from anveshan.config import load_settings
from anveshan.eval import metrics as M
from anveshan.eval.caption_stats import paired_bootstrap


def load_scores(run: Path) -> dict[str, M.Score]:
    return {r["id"]: M.Score(**r) for r in pl.read_parquet(run / "scores.parquet").to_dicts()}


def measures(main_iou: float) -> dict[str, tuple[callable, callable]]:
    """name -> (which questions, value of one question)."""
    def reach(r):
        return M.reaches(r.iou, main_iou)

    return {
        f"find, IoU >= {main_iou:g}": (lambda r: r.type == "find", reach),
        "find, mean IoU": (lambda r: r.type == "find", lambda r: r.iou),
        f"next, IoU >= {main_iou:g}": (lambda r: r.type == "next", reach),
        "next, mean IoU": (lambda r: r.type == "next", lambda r: r.iou),
        "order, yes questions": (lambda r: r.type == "order" and r.expected == "yes", lambda r: r.correct),
        "order, no questions": (lambda r: r.type == "order" and r.expected == "no", lambda r: r.correct),
        "level 0, yes questions": (lambda r: r.level == 0 and r.expected == "yes", lambda r: r.correct),
        "level 0, no questions": (lambda r: r.level == 0 and r.expected == "no", lambda r: r.correct),
        "detail, yes questions": (lambda r: r.type == "detail" and r.expected == "yes", lambda r: r.correct),
        "detail, no questions": (lambda r: r.type == "detail" and r.expected == "no", lambda r: r.correct),
        "never, correct not found": (lambda r: r.type == "never", lambda r: r.correct),
        "levels 1-2, wrongful refusals": (lambda r: r.level in (1, 2), lambda r: r.refusal),
    }


def compare(a: dict[str, M.Score], b: dict[str, M.Score], *, main_iou: float, n_boot: int, seed: int) -> list[dict]:
    """One row per measure over the questions both runs scored; diff = B - A."""
    ids = sorted(a.keys() & b.keys())
    out = []
    for name, (use, value) in measures(main_iou).items():
        chosen = [i for i in ids if use(a[i])]
        if not chosen:
            continue
        per_video: dict[str, dict[str, list[float]]] = {}
        for i in chosen:
            v = per_video.setdefault(a[i].video, {"a": [], "b": []})
            v["a"].append(float(value(a[i])))
            v["b"].append(float(value(b[i])))

        def stat(run: str, videos: list[str], per_video=per_video) -> float:
            xs = [x for v in videos for x in per_video[v][run]]
            return sum(xs) / len(xs)

        r = paired_bootstrap(sorted(per_video), stat, n_boot, seed, models=("b", "a"))
        better = sum(float(value(b[i])) > float(value(a[i])) for i in chosen)
        worse = sum(float(value(b[i])) < float(value(a[i])) for i in chosen)
        out.append({"measure": name, "n": len(chosen), "videos": len(per_video), "a": stat("a", sorted(per_video)),
                    "b": stat("b", sorted(per_video)), "diff": r["diff"], "low": r["ci_low"], "high": r["ci_high"],
                    "up": better, "down": worse})
    return out


def table(rows: list[dict]) -> str:
    out = ["| Measure | Questions | Videos | A | B | B - A | 95% interval | Up / down |", "|" + "---|" * 8]
    for r in rows:
        clear = " *" if r["low"] > 0 or r["high"] < 0 else ""
        out.append(f"| {r['measure']} | {r['n']} | {r['videos']} | {r['a']:.3f} | {r['b']:.3f} | {r['diff']:+.3f}{clear} | "
                   f"{r['low']:+.3f} to {r['high']:+.3f} | {r['up']} / {r['down']} |")
    return "\n".join([*out, "", "* the interval doesn't include 0"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m anveshan.eval.compare_runs")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    args = p.parse_args(argv)
    h = load_settings().eval.harness
    a, b = load_scores(args.a), load_scores(args.b)
    if a.keys() != b.keys():
        print(f"note: {len(a.keys() ^ b.keys())} questions are only in one of the runs and are left out")
    print(f"A: {args.a}\nB: {args.b}\n\n" + table(compare(a, b, main_iou=h.main_iou, n_boot=h.n_boot, seed=h.seed)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
