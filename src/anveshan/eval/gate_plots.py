"""Charts for the gate evaluation (matplotlib, PNG). Called by gate_eval; no metric logic here."""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; never open a window
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.patches import Patch

from anveshan.config import GateSettings
from anveshan.eval.gate_sweep import USES_DETECTOR, USES_MOTION

MODE_COLORS = {"none": "#444444", "motion": "#1f77b4", "detector": "#d62728",
               "motion_and_detector": "#9467bd"}
REASON_COLORS = {"all": "#7f7f7f", "motion": "#1f77b4", "detector": "#d62728",
                 "motion+detector": "#9467bd", "heartbeat": "#ff7f0e"}
EVENT_COLORS = {"found": "#2ca02c", "partial": "#ff7f0e", "lost": "#d62728"}
DROPPED = "#e0e0e0"


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- trade-off


def tradeoff(settings: pl.DataFrame, best: pl.DataFrame, targets, tau: float, title: str,
             out_path: Path) -> None:
    """recall@tau vs skip rate for one variant: the main chart for choosing a gate."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for (mode, hb), g in settings.group_by("mode", "heartbeat", maintain_order=True):
        ax.scatter(g["skip_rate"], g["recall"], c=MODE_COLORS.get(mode, "k"),
                   marker="^" if hb else "o", s=40, alpha=0.8, edgecolors="none",
                   label=f"{mode}" + ("" if mode == "none" else f", heartbeat {'on' if hb else 'off'}"))
    ceiling = settings.filter(pl.col("setting_id") == "none")["recall"]
    if ceiling.len():
        ax.axhline(ceiling[0], color="k", ls="--", lw=1)
        ax.text(0.99, ceiling[0], f"grid ceiling {ceiling[0]:.3f} ", va="bottom", ha="right", fontsize=8)
    # Labels on the right: the high-recall settings crowd the left end of these lines.
    for t in targets:
        ax.axhline(t, color="grey", ls=":", lw=1)
        ax.text(0.99, t, f"target {t:g} ", va="top", ha="right", fontsize=8, color="grey")

    # Highlight and label the default and best-at-target settings.
    labels: dict[str, list[str]] = {}
    for r in best.filter(pl.col("setting_id").is_not_null()).iter_rows(named=True):
        labels.setdefault(r["setting_id"], []).append(f"best@{r['target']:g}")
    for r in settings.filter(pl.col("setting_id") == "default").iter_rows(named=True):
        labels.setdefault("default", []).insert(0, "default")
    offsets = [(10, -22), (10, 14), (40, -44), (40, 34)]  # staggered so nearby labels don't collide
    for k, (sid, tags) in enumerate(labels.items()):
        row = settings.filter(pl.col("setting_id") == sid)
        if not row.height:
            continue
        x, y = row["skip_rate"][0], row["recall"][0]
        ax.scatter([x], [y], s=160, facecolors="none", edgecolors="k", linewidths=1.5, zorder=5)
        text = sid if tags == ["default"] else f"{sid}\n({', '.join(tags)})"
        ax.annotate(text, (x, y), xytext=offsets[k % len(offsets)], textcoords="offset points",
                    fontsize=7.5, arrowprops={"arrowstyle": "-", "lw": 0.6})
    ymin = max(0.0, min(settings["recall"].min() or 0, min(targets)) - 0.05)
    ax.set_ylim(ymin, 1.01)
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("skip rate (share of windows dropped, pooled over videos)")
    ax.set_ylabel(f"recall@{tau:g} (share of events ≥{tau:g} covered)")
    ax.set_title(f"Gate trade-off: {title}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    _save(fig, out_path)


# ---------------------------------------------------------------- per category


def per_category(per_cat: pl.DataFrame, best: pl.DataFrame, target: float, tau: float,
                 out_path: Path) -> None:
    """Grouped bars: recall@tau per category, one bar per variant, at its best@target setting."""
    picks = best.filter(pl.col("target") == target)
    series, missing = [], []
    for r in picks.iter_rows(named=True):
        name = f"{r['grid']} {r['detector_model']}"
        if r.get("setting_id") is None:
            missing.append(name)
            continue
        d = per_cat.filter((pl.col("grid") == r["grid"]) & (pl.col("detector_model") == r["detector_model"])
                           & (pl.col("setting_id") == r["setting_id"]) & (pl.col("events") > 0))
        series.append((f"{name}: {r['setting_id']}", dict(d.select("category", "recall").iter_rows())))
    cats = sorted({c for _, d in series for c in d})
    fig, ax = plt.subplots(figsize=(max(10, 0.9 * len(cats) + 3), 5.5))
    n = max(1, len(series))
    width = 0.8 / n
    x = np.arange(len(cats))
    for i, (label, d) in enumerate(series):
        ax.bar(x + (i - (n - 1) / 2) * width, [d.get(c, np.nan) for c in cats], width, label=label)
    ax.set_xticks(x, cats, rotation=35, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"recall@{tau:g}")
    ax.set_xlabel("category")
    title = f"Recall per category at each variant's best setting for target {target:g}"
    if missing:
        title += f"\n(no setting reaches {target:g}: {', '.join(missing)})"
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    _save(fig, out_path)


# ---------------------------------------------------------------- per-video timeline


def _event_status(coverage: float, covered: float, tau: float) -> str:
    if covered <= 1e-9:
        return "lost"
    return "found" if coverage >= tau - 1e-9 else "partial"


def timeline(*, video_id: str, category: str, grid: str, model: str, setting_id: str,
             perception_dir: Path, windows: pl.DataFrame, events: pl.DataFrame, gate: GateSettings,
             default_gate: GateSettings, tau: float, sentence_chars: int, duration: float,
             out_path: Path) -> None:
    """Four stacked panels sharing the time axis; explains why each event was kept or lost."""
    frames = pl.read_parquet(perception_dir / "frames.parquet")
    dets = pl.read_parquet(perception_dir / "detections.parquet")
    windows = windows.sort("window_idx")
    events = events.sort("event_idx")
    n_ev = max(1, events.height)
    fig, axes = plt.subplots(
        4, 1, figsize=(15, 7.5 + 0.18 * n_ev), sharex=True,
        gridspec_kw={"height_ratios": [2.2, 2.2, 1.4, max(1.2, 0.3 * n_ev)]})
    ax_m, ax_d, ax_w, ax_e = axes
    t = frames["t"].to_numpy()

    # 1. motion: per-frame signal (thin) and the window statistic the gate thresholds (steps).
    uses_motion = gate.mode in USES_MOTION
    col = gate.motion.signal if uses_motion else "diff_frac_p90"
    base = col.rsplit("_", 1)[0]
    raw = frames[base].cast(pl.Float64).fill_null(np.nan).to_numpy()
    if base == "mog2_frac":
        raw = np.where(frames["mog2_warmup"].to_numpy(), np.nan, raw)
    ax_m.plot(t, raw, lw=0.6, color="#9ecae1", label=f"{base} per frame")
    for i, (s, e, v) in enumerate(windows.select("start", "end", col).iter_rows()):
        if v is not None:
            ax_m.hlines(v, s, e, colors="#08519c", lw=1.6, label=f"{col} per window" if i == 0 else None)
    if uses_motion:
        ax_m.axhline(gate.motion.threshold, color="r", ls="--", lw=1,
                     label=f"threshold {gate.motion.threshold:.4g}")
        ax_m.set_title(f"motion: {col} (gate signal)", fontsize=9, loc="left")
    else:
        ax_m.set_title(f"motion: {col} (context only; this gate ignores motion)", fontsize=9, loc="left")
    ax_m.set_ylabel("fraction of pixels")
    ax_m.legend(fontsize=7, loc="upper right")

    # 2. detector counts per frame for the gate's classes, at the gate's min_conf.
    det_gate = gate if gate.mode in USES_DETECTOR else default_gate
    classes = det_gate.detector.classes
    conf = det_gate.detector.min_conf
    strong = dets.filter((pl.col("conf") >= conf) & pl.col("class_name").is_in(classes))
    per = strong.group_by("frame_idx", "class_name").len()
    pos = {f: i for i, f in enumerate(frames["frame_idx"].to_list())}
    plotted = False
    for c in classes:
        sub = per.filter(pl.col("class_name") == c)
        if not sub.height:
            continue
        counts = np.zeros(len(t))
        for f, n in sub.select("frame_idx", "len").iter_rows():
            if f in pos:
                counts[pos[f]] = n
        ax_d.step(t, counts, where="mid", lw=0.9, label=c)
        plotted = True
    note = "" if gate.mode in USES_DETECTOR else " (default gate classes; this gate ignores detections)"
    ax_d.set_title(f"detections per frame, conf ≥ {conf:g}, min_frames {det_gate.detector.min_frames}"
                   f"{note}", fontsize=9, loc="left")
    ax_d.set_ylabel("objects")
    if plotted:
        ax_d.legend(fontsize=7, loc="upper right", ncol=min(5, len(classes)))

    # 3. windows: two alternating rows so overlapping windows stay visible.
    for r in windows.iter_rows(named=True):
        y = r["window_idx"] % 2
        color = REASON_COLORS.get(r["keep_reason"], "k") if r["keep"] else DROPPED
        ax_w.barh(y, r["end"] - r["start"], left=r["start"], height=0.8, color=color,
                  edgecolor="k" if r["is_heartbeat"] else "none", lw=0.8,
                  hatch="//" if r["is_heartbeat"] else None)
    ax_w.set_yticks([0, 1], ["even", "odd"])
    ax_w.set_ylabel("windows")
    reasons = sorted({r for r in windows["keep_reason"].drop_nulls().to_list()})
    ax_w.legend(handles=[Patch(color=REASON_COLORS.get(r, "k"), label=f"kept: {r}") for r in reasons]
                + [Patch(color=DROPPED, label="dropped"),
                   Patch(facecolor="white", edgecolor="k", hatch="//", label="heartbeat window")],
                fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=4, frameon=False)
    kept = int(windows["keep"].sum())
    ax_w.set_title(f"windows ({grid}): {kept}/{windows.height} kept", fontsize=9, loc="left")

    # 4. UCA events, one row each, coloured by coverage.
    lines = []
    for k, r in enumerate(events.iter_rows(named=True)):
        st = _event_status(r["coverage"], r["covered"], tau)
        ax_e.barh(k, r["end"] - r["start"], left=r["start"], height=0.7, color=EVENT_COLORS[st])
        ax_e.text(r["start"], k, f" {r['event_idx']}", va="center", fontsize=7)
        sent = textwrap.shorten(r["sentence"], sentence_chars, placeholder="…")
        lines.append(f"{r['event_idx']}: [{st} {r['coverage']:.2f}] {sent}")
    ax_e.set_ylim(-0.6, n_ev - 0.4)
    ax_e.invert_yaxis()
    ax_e.set_yticks([])
    ax_e.set_ylabel("UCA events")
    ax_e.legend(handles=[Patch(color=EVENT_COLORS["found"], label=f"covered ≥ {tau:g}"),
                         Patch(color=EVENT_COLORS["partial"], label=f"partial (0 < cov < {tau:g})"),
                         Patch(color=EVENT_COLORS["lost"], label="lost (0)")],
                fontsize=7, loc="lower right", ncol=3)
    ax_e.set_xlabel("time (s)")
    ax_e.set_xlim(0, duration)
    if lines:
        fig.text(1.0, 0.5, "\n".join(lines), fontsize=7, va="center", ha="left", family="monospace")
    fig.suptitle(f"{video_id} ({category}) | {grid} {model} | setting {setting_id}", fontsize=11)
    fig.tight_layout()
    _save(fig, out_path)
