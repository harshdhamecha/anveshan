"""Charts for Stage 3c (matplotlib, PNG). Called by gate_impact; no metric logic here.

Colours: categorical slots 1-2 of the dataviz reference palette (blue, orange), checked with its
validator (CVD and normal-vision separation pass; orange is below 3:1 contrast on white, so every
point also carries a marker shape and the models are named in the legend and next to the points).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; never open a window
import matplotlib.pyplot as plt
import polars as pl

MODELS = {"gemini": ("Gemini 3.8 Flash", "#257de0", "o"), "qwen": ("Qwen3-VL-8B", "#f47230", "s")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def short_label(gid: str) -> str:
    """mot_dfp90_q50_hb1 -> 'mot q50 hb1'; md_dfp90_q25_c0.3_f1_pva_hb0 -> 'md q25 c0.3 f1 hb0'.
    The motion signal (always diff_frac_p90 here) and class set are named in the report's table."""
    if gid in ("none", "default"):
        return "none (dense)" if gid == "none" else "default"
    keep = [p for p in gid.split("_") if not p.startswith(("df", "m2", "pv"))]
    return " ".join(keep)


def tradeoff(head: pl.DataFrame, tag: str, ylabel: str, out: Path) -> None:
    """y = recall (`tag`: recall | anomaly) vs x = Gemini $ per camera-day (steady price), one point per
    gate per model. Qwen sits at Gemini's x for the same gate: both models caption the same kept windows,
    so x reads as "how much this gate keeps". Filled = Pareto-optimal for that model (on its own cost:
    Gemini $, Qwen GPU-hours); hollow = dominated. The step line joins each model's Pareto points."""
    ycol = {"recall": "{m}_caption_recall", "anomaly": "{m}_anomaly_event_recall"}[tag]
    xs = head["gemini_usd_per_camera_day_steady"].to_list()
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(right=0.89)
    for m, (name, color, marker) in MODELS.items():
        ys = head[ycol.format(m=m)].to_list()
        par = head[f"pareto_{m}_{tag}"].to_list()
        pts = sorted((x, y) for x, y, p in zip(xs, ys, par) if p)
        ax.step([p[0] for p in pts], [p[1] for p in pts], where="post", color=color, lw=2, alpha=0.55, zorder=2)
        for x, y, p in zip(xs, ys, par):
            ax.scatter([x], [y], s=70, marker=marker, facecolors=color if p else "white", edgecolors=color,
                       linewidths=2, zorder=3)
        ax.scatter([], [], s=70, marker=marker, facecolors=color, edgecolors=color, label=f"{name}: Pareto-optimal")
        ax.scatter([], [], s=70, marker=marker, facecolors="white", edgecolors=color, linewidths=2,
                   label=f"{name}: dominated")
    # gate labels: a number above the higher point of each gate, names in a key beside the plot
    # (ten names in a $20-47 range collide however they are offset)
    key = []
    for i, gid in enumerate(head["gate"].to_list()):
        top = max(head[ycol.format(m=m)][i] for m in MODELS)
        strong = gid in ("none", "default")
        ax.annotate(str(i + 1), (xs[i], top), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8.5, color=INK, fontweight="bold" if strong else "normal")
        key.append(f"{i + 1:>2}  {short_label(gid)}")
    fig.text(0.905, 0.86, "Gates\n" + "\n".join(key), va="top", ha="left", fontsize=8.5, color=INK,
             family="monospace", linespacing=1.5)
    ax.set_xlabel("Gemini cost per camera-day, USD (steady-state price; Qwen points use the same gate's x)", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(f"{ylabel} vs captioning cost, per gate (dev, 8/6 grid)", color=INK, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.tick_params(colors=INK2)
    ax.set_ylim(0, min(1.0, ax.get_ylim()[1] + 0.08))
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
