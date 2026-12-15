"""Charts for Stage 1c (matplotlib, PNG). Called by track_gate; no metric logic here.

Colours: categorical slots 1-2 of the dataviz reference palette (busy = blue, quiet = orange), validated
for CVD separation; orange is below 3:1 on white, so lines are also told apart by style and named in the
legend.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

SERIES = {True: ("busy windows (overlap a UCA event)", "#257de0", "-"),
          False: ("quiet windows", "#f47230", "--")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FLOOR = 1e-3  # values below are drawn at the floor (log axis)


def distributions(wm: pl.DataFrame, tg, out: Path) -> None:
    """ECDF of the window-level max travel / shape per class group, busy vs quiet. Read: at threshold x,
    the gap between the lines is how well x separates busy from quiet windows (1 - line = share active)."""
    groups = list(tg.class_groups)
    fig, axes = plt.subplots(len(groups), 2, figsize=(12, 4.2 * len(groups)), squeeze=False)
    for i, g in enumerate(groups):
        for j, (col, name, ths) in enumerate((("max_travel", "travel (body sizes)", tg.preview_travel),
                                               ("max_shape", "shape (relative size change)", tg.preview_shape))):
            ax = axes[i][j]
            for busy, (label, color, ls) in SERIES.items():
                v = wm.filter((pl.col("group") == g) & (pl.col("busy") == busy))[col].drop_nulls().to_numpy()
                if not v.size:
                    continue
                v = np.sort(np.maximum(v, FLOOR))
                ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", color=color, ls=ls, lw=2,
                        label=f"{label}, n={v.size}")
            for th in ths:
                ax.axvline(th, color="#999999", lw=0.8, ls=":")
                ax.text(th, 0.02, f" {th:g}", color=INK2, fontsize=8)
            ax.set_xscale("log")
            ax.set_xlim(FLOOR, 20)
            ax.set_ylim(0, 1.01)
            ax.set_title(f"{g}: largest {name} in the window", color=INK, loc="left", fontsize=10)
            ax.set_xlabel(f"{name}, log scale (values < {FLOOR:g} drawn at {FLOOR:g})", color=INK2, fontsize=9)
            ax.set_ylabel("share of windows at or below x", color=INK2, fontsize=9)
            ax.grid(True, color=GRID, lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Track activity per window (dev, {tg.grid}, {Path(tg.detector).stem}; tracks with >= {tg.min_obs} "
                 f"boxes at conf >= {tg.min_conf:g}; shape only for boxes >= {tg.min_shape_size_px:g} px)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)


TRACK_HB = {True: ("track gate, heartbeat on", "#257de0", "o"), False: ("track gate, heartbeat off", "#257de0", "s")}
MOTION = ("Stage 1b motion Pareto front", "#f47230")
REF = ("references (dense, default, detector presence)", "#191919", "D")


def compare_plot(R: pl.DataFrame, M: pl.DataFrame, SL: pl.DataFrame, out: Path) -> None:
    """Left: coverage recall@0.5 vs skip rate (dev). Right: the same coverage vs the share of QUIET windows
    kept (where cost goes on a real camera; lower is cheaper). Track settings in blue (circle = heartbeat on,
    square = off), Stage 1b's motion front as an orange line, references in black; shortlist candidates ringed."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2))
    sl = set(SL["setting_id"])
    for ax, xcol, xlabel in ((axes[0], "skip_rate", "skip rate (share of windows dropped, dev)"),
                             (axes[1], "keep_quiet", "share of quiet windows kept (dev; lower = cheaper)")):
        for hb, (label, color, marker) in TRACK_HB.items():
            d = R.filter((pl.col("mode") == "track") & (pl.col("heartbeat") == hb))
            ax.scatter(d[xcol], d["recall@0.5"], s=46, marker=marker, facecolors=color if hb else "white",
                       edgecolors=color, linewidths=1.6, label=label, zorder=3)
        m = M.sort(xcol)
        ax.plot(m[xcol], m["recall@0.5"], color=MOTION[1], lw=2, ls="--", marker="^", ms=6, label=MOTION[0], zorder=2)
        ref = R.filter(pl.col("mode") != "track")
        ax.scatter(ref[xcol], ref["recall@0.5"], s=50, marker=REF[2], color=REF[1], label=REF[0], zorder=4)
        offsets = [(6, -14), (-10, 8), (6, -26), (6, 8)]  # alternate so neighbouring references don't collide
        for k, r in enumerate(ref.sort(xcol).iter_rows(named=True)):
            ax.annotate(r["setting_id"].replace("det_c0.3_f2_pva_", "det presence "), (r[xcol], r["recall@0.5"]),
                        xytext=offsets[k % len(offsets)], textcoords="offset points", fontsize=7.5, color=INK2,
                        ha="right" if offsets[k % len(offsets)][0] < 0 else "left")
        c = R.filter(pl.col("setting_id").is_in(list(sl)) & (pl.col("mode") == "track"))
        ax.scatter(c[xcol], c["recall@0.5"], s=170, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=5,
                   label="shortlist candidate")
        ax.set_xlabel(xlabel, color=INK2)
        ax.set_ylabel("coverage recall@0.5 (dev)", color=INK2)
        ax.grid(True, color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(0.25, 1.02)
        ax.set_xlim(-0.02, 1.0)
    axes[0].set_title("Coverage vs skip rate", color=INK, loc="left")
    axes[1].set_title("Coverage vs quiet windows kept", color=INK, loc="left")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
