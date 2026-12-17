"""Choose the caption judge: sample UCA events, build blinded items, label them, run judges, report.

    uv run python -m anveshan.eval.judge_select sample   # Steps 1b-2: sample_v1.csv, items_v1.jsonl, items_key_v1.csv
    uv run python -m anveshan.eval.judge_select label    # Step 3: runs/judge/selection/labeling/label.html (+ event clips)
    uv run python -m anveshan.eval.judge_select run [--yes] [--limit N] [--judges ID ...]   # Step 4
    uv run python -m anveshan.eval.judge_select report [--run DIR]   # Step 6, only with complete labels

Step 1a (crime/other labels for every dev crime-video sentence) has no command: Claude Code made
those labels by reading the sentences; they are in eval/judge/sentence_labels_v1.csv.

Blinding: items_v1.jsonl and label.html never contain a captioning model's name or tag. Only
items_key_v1.csv maps item -> model, and only `report` reads it. `run` prints progress and token
counts only, so nobody sees what a judge said before the labels are complete.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.caption.cache import tables_dir
from anveshan.config import ROOT, Settings, load_settings
from anveshan.eval.judge import (
    JudgeItem,
    JudgeResult,
    cost_usd,
    fmt_ref_time,
    format_captions,
    judge_all,
    load_prompt,
    make_judge,
)
from anveshan.eval.uca import build_events, load_uca
from anveshan.ingest.runlog import (
    git_info,
    grid_tag,
    new_run_dir,
    package_versions,
    run_folder,
    video_dir,
    write_json_atomic,
)
from anveshan.ingest.videos import load_videos

log = logging.getLogger("anveshan.eval.judge_select")
EVAL_DIR = ROOT / "eval" / "judge"
LABELS = ("described", "not_described", "unsure")
NORMAL = "Normal"
EPS = 1e-6
PACKAGES = ("anthropic", "polars", "numpy", "pydantic", "av")


# ---------------------------------------------------------------- versioned files


def vpath(name: str, version: int, ext: str) -> Path:
    return EVAL_DIR / f"{name}_v{version}.{ext}"


def refuse_overwrite(*paths: Path) -> None:
    """Versioned eval files are immutable: a new sample means a new version number."""
    existing = [str(p.relative_to(ROOT)) for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite immutable files {existing}; "
                         "bump eval.judge_select.version for a new sample")


def file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- overlap rule


def overlap_threshold(duration: float, min_overlap_s: float) -> float:
    """A window counts if it covers min(1 s, event duration) of the event: a long event needs a
    real second of overlap (not a sliver at a window edge); a 0.4 s event needs to be fully inside
    the window, since a partial overlap of a very short event shows almost none of it."""
    return min(min_overlap_s, duration)


def overlapping_windows(windows: list[dict], start: float, end: float, min_overlap_s: float) -> list[dict]:
    need = overlap_threshold(end - start, min_overlap_s)
    return [w for w in windows if min(w["end"], end) - max(w["start"], start) >= need - EPS]


def exclusion_reason(per_model: dict[str, list[dict]]) -> str | None:
    """Why an event can't be an item (None = usable). per_model: overlapping windows per model."""
    if not any(per_model.values()):
        return "no_window"  # grid loss: no window covers enough of the event
    if any(all(w["status"] != "ok" for w in ws) for ws in per_model.values()):
        return "all_windows_failed"  # no caption to judge for at least one model
    return None


# ---------------------------------------------------------------- inputs


def load_sentence_labels(path: Path) -> dict[tuple[str, int], str]:
    df = pl.read_csv(path)
    bad = df.filter(~pl.col("label").is_in(["crime", "other"]))
    if bad.height:
        raise ValueError(f"{path}: labels must be crime/other, found {bad['label'].unique().to_list()}")
    return {(r["video_id"], r["event_idx"]): r["label"] for r in df.iter_rows(named=True)}


def load_caption_windows(s: Settings, tag: str, grid: str, split: str) -> dict[str, list[dict]]:
    """{video_id: [window dict with its caption events]} for one captioning model and split."""
    d = tables_dir(s.paths.captions, tag, grid, split)
    return caption_windows_from_tables(pl.read_parquet(d / "windows.parquet"), pl.read_parquet(d / "events.parquet"))


def caption_windows_from_tables(wins: pl.DataFrame, evs: pl.DataFrame) -> dict[str, list[dict]]:
    """Same structure as load_caption_windows, from Stage 2-schema windows/events tables."""
    wins = wins.sort("video_id", "window_idx")
    evs = evs.sort("video_id", "window_idx", "event_idx")
    ev_by = defaultdict(list)
    for e in evs.iter_rows(named=True):
        ev_by[(e["video_id"], e["window_idx"])].append(
            {k: e[k] for k in ("who", "action", "objects", "where", "phase")})
    out = defaultdict(list)
    for w in wins.iter_rows(named=True):
        out[w["video_id"]].append({"window_idx": w["window_idx"], "start": w["start"], "end": w["end"],
                                   "status": w["status"], "scene": w["scene"],
                                   "events": ev_by.get((w["video_id"], w["window_idx"]), [])})
    return out


def model_tags(s: Settings) -> list[str]:
    # Stage 3a labelled Stage 2's v1 captions, so it stays on them after the Qwen setup changes
    return [s.captioning.qwen.stage2_tag, s.captioning.gemini.tag]


def load_candidates(s: Settings) -> tuple[pl.DataFrame, dict[str, dict[str, list[dict]]], dict]:
    """All dev UCA events with their Step 1a label and exclusion reason (None = usable)."""
    js = s.eval.judge_select
    W, S = (float(x) for x in js.grid.split("/"))
    gt = grid_tag(W, S)
    entries = load_videos(s, "dev")
    cats = {e.video_id: e.category for e in entries}
    wm = s.captioning.windows_from
    durations = {v: json.loads((video_dir(s, v, wm) / "meta.json").read_text())["duration"] for v in cats}
    gate = s.eval.gate_eval
    events, checks = build_events(load_uca(js.annotations), cats, durations, list(cats),
                                  gate.duration_mismatch_s if gate else 1.0, [js.short_s])
    labels = load_sentence_labels(js.sentence_labels)
    caps = {tag: load_caption_windows(s, tag, gt, "dev") for tag in model_tags(s)}
    rows = []
    for e in events.iter_rows(named=True):
        crime_video = e["category"] != NORMAL
        label = labels.get((e["video_id"], e["event_idx"])) if crime_video else None
        if crime_video and label is None:
            raise ValueError(f"no Step 1a label for {e['video_id']} #{e['event_idx']}")
        per_model = {t: overlapping_windows(caps[t].get(e["video_id"], []), e["start"], e["end"],
                                            js.min_overlap_s) for t in caps}
        reason = exclusion_reason(per_model)
        rows.append({**e, "label": label, "excluded": reason,
                     "event_id": f"{e['video_id']}#{e['event_idx']}"})
    return pl.DataFrame(rows), caps, checks


# ---------------------------------------------------------------- sampler


def sample_events(cand: pl.DataFrame, js, seed: int) -> tuple[list[dict], dict]:
    """Pick the sample. Returns (rows in pick order, notes for the summary/manifest).

    1. Crime: only usable events labelled `crime`. Every category first gets up to
       min_per_category (in a seeded random category order), then the rest is filled round-robin
       over categories, never more than max_per_video per video.
    2. If fewer than n_crime crime events can be taken, all are taken and normal events fill up
       to n_total (decision of 2026-12-12; the cap stays at max_per_video).
    3. Normal: round-robin over the normal videos (seeded order), same cap.
    4. Short events: while fewer than min_short events are under short_s, swap a long pick for an
       unpicked short one from the same stratum (same crime category, or normal) if the cap allows.
    """
    rng = random.Random(seed)
    usable = cand.filter(pl.col("excluded").is_null())
    rows = {r["event_id"]: r for r in usable.iter_rows(named=True)}
    crime = sorted(e for e, r in rows.items() if r["category"] != NORMAL and r["label"] == "crime")
    normal = sorted(e for e, r in rows.items() if r["category"] == NORMAL)
    per_video: Counter = Counter()
    picked: list[str] = []

    def take(eid: str) -> bool:
        v = rows[eid]["video_id"]
        if per_video[v] >= js.max_per_video:
            return False
        per_video[v] += 1
        picked.append(eid)
        return True

    by_cat: dict[str, list[str]] = defaultdict(list)
    for e in crime:
        by_cat[rows[e]["category"]].append(e)
    cats = sorted(by_cat)
    rng.shuffle(cats)
    for c in cats:
        rng.shuffle(by_cat[c])
    queues = {c: list(by_cat[c]) for c in cats}
    n_crime = 0
    for c in cats:  # phase 1: category minimum
        got = 0
        while got < js.min_per_category and queues[c] and n_crime < js.n_crime:
            if take(queues[c].pop(0)):
                got += 1
                n_crime += 1
    while n_crime < js.n_crime and any(queues.values()):  # phase 2: round-robin
        for c in cats:
            if n_crime >= js.n_crime:
                break
            while queues[c]:
                if take(queues[c].pop(0)):
                    n_crime += 1
                    break
    n_normal_target = js.n_total - n_crime
    by_vid: dict[str, list[str]] = defaultdict(list)
    for e in normal:
        by_vid[rows[e]["video_id"]].append(e)
    vids = sorted(by_vid)
    rng.shuffle(vids)
    for v in vids:
        rng.shuffle(by_vid[v])
    n_norm = 0
    while n_norm < n_normal_target and any(by_vid.values()):
        for v in vids:
            if n_norm >= n_normal_target:
                break
            while by_vid[v]:
                if take(by_vid[v].pop(0)):
                    n_norm += 1
                    break

    def is_short(e: str) -> bool:
        return rows[e]["duration"] < js.short_s

    def stratum(e: str) -> str:
        return rows[e]["category"] if rows[e]["category"] != NORMAL else NORMAL

    swaps = 0
    while sum(map(is_short, picked)) < js.min_short:
        pool = [e for e in crime + normal if e not in picked and is_short(e)]
        options = []
        for s_ in pool:
            for p in picked:
                if is_short(p) or stratum(p) != stratum(s_):
                    continue
                vs, vp = rows[s_]["video_id"], rows[p]["video_id"]
                if vs == vp or per_video[vs] < js.max_per_video:
                    options.append((p, s_))
        if not options:
            break
        # prefer swaps that keep every picked video in the sample (same video, or the removed
        # pick's video keeps at least one other event), so the spread across videos survives
        keep = [(p, s_) for p, s_ in options
                if rows[p]["video_id"] == rows[s_]["video_id"] or per_video[rows[p]["video_id"]] > 1]
        options = keep or options
        p, s_ = options[rng.randrange(len(options))]
        picked[picked.index(p)] = s_
        per_video[rows[p]["video_id"]] -= 1
        per_video[rows[s_]["video_id"]] += 1
        swaps += 1

    crime_avail = len(crime)
    crime_cap = sum(min(js.max_per_video, n) for n in Counter(rows[e]["video_id"] for e in crime).values())
    notes = {
        "crime_usable": crime_avail,
        "crime_usable_within_video_cap": crime_cap,
        "crime_taken": n_crime,
        "normal_taken": n_norm,
        "crime_shortfall_filled_with_normal": max(0, js.n_crime - n_crime),
        "categories_below_min": {c: len(by_cat[c]) for c in cats
                                 if sum(rows[e]["category"] == c for e in picked) < js.min_per_category},
        "short_events": sum(map(is_short, picked)),
        "short_swaps": swaps,
        "short_events_available": sum(map(is_short, crime + normal)),
    }
    if len(picked) < js.n_total:
        raise SystemExit(f"only {len(picked)} events could be sampled (need {js.n_total}): {notes}")
    return [rows[e] for e in picked], notes


def summary_lines(sample: list[dict], cand: pl.DataFrame, notes: dict, short_s: float) -> list[str]:
    ex = cand.filter(pl.col("excluded").is_not_null())
    L = [f"sample: {len(sample)} events = {notes['crime_taken']} crime + {notes['normal_taken']} normal"]
    if notes["crime_shortfall_filled_with_normal"]:
        L.append(f"  NOTE: only {notes['crime_usable_within_video_cap']} crime events usable within the per-video cap "
                 f"({notes['crime_usable']} usable in total); {notes['crime_shortfall_filled_with_normal']} slot(s) "
                 "filled with normal events")
    if notes["categories_below_min"]:
        L.append(f"  categories below the per-category minimum (usable crime events): {notes['categories_below_min']}")
    L.append(f"excluded from candidates: {dict(Counter(ex['excluded'].to_list()))} "
             f"(crime-labelled: {dict(Counter(ex.filter(pl.col('label') == 'crime')['excluded'].to_list()))})")
    L.append("by category: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["category"] for r in sample).items())))
    b = Counter("<2s" if r["duration"] < short_s else ("2-8s" if r["duration"] <= 8 else ">8s") for r in sample)
    L.append(f"by duration: {dict(sorted(b.items()))} (short events available: {notes['short_events_available']}, "
             f"swaps made: {notes['short_swaps']})")
    L.append("by video: " + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r["video_id"] for r in sample).items())))
    return L


# ---------------------------------------------------------------- items


def build_items(sample: list[dict], caps: dict[str, dict[str, list[dict]]], min_overlap_s: float,
                seed: int) -> tuple[list[dict], list[dict]]:
    """80 items (each event x each captioning model), shuffled; returns (items, key rows).

    Items carry only what the judge and the labeller see, plus the clip span. The model tag lives
    in the key rows only."""
    rng = random.Random(seed + 1)  # separate stream from the sampler
    items, key = [], []
    ids: set[str] = set()
    for r in sample:
        for tag in sorted(caps):
            ws = overlapping_windows(caps[tag][r["video_id"]], r["start"], r["end"], min_overlap_s)
            text, n = format_captions(ws)
            while (iid := f"{rng.getrandbits(32):08x}") in ids:
                pass
            ids.add(iid)
            items.append({"item_id": iid, "event_id": r["event_id"], "video_id": r["video_id"],
                          "event_idx": r["event_idx"], "category": r["category"], "sentence": r["sentence"],
                          "start": r["start"], "end": r["end"], "clip_start": min(w["start"] for w in ws),
                          "clip_end": max(w["end"] for w in ws), "window_idx": [w["window_idx"] for w in ws],
                          "n_events": n, "captions": text})
            key.append({"item_id": iid, "event_id": r["event_id"], "model_tag": tag})
    rng.shuffle(items)
    order = {it["item_id"]: i for i, it in enumerate(items)}
    key.sort(key=lambda k: order[k["item_id"]])
    return items, key


def to_judge_item(it: dict) -> JudgeItem:
    return JudgeItem(it["item_id"], it["sentence"], it["start"], it["end"], it["captions"], it["n_events"])


def load_items(version: int) -> list[dict]:
    return [json.loads(line) for line in vpath("items", version, "jsonl").read_text().splitlines() if line]


# ---------------------------------------------------------------- metrics


def confusion(human: list[bool], judge: list[bool]) -> dict:
    """Rows = human label, columns = judge answer. "lenient" = judge yes, human no."""
    c = Counter(zip(human, judge))
    return {"both_yes": c[(True, True)], "both_no": c[(False, False)],
            "lenient": c[(False, True)], "strict": c[(True, False)]}


def agreement(human: list[bool], judge: list[bool]) -> tuple[int, int]:
    return sum(h == j for h, j in zip(human, judge)), len(human)


def cohen_kappa(human: list[bool], judge: list[bool]) -> float | None:
    """Agreement corrected for chance: (p_o - p_e) / (1 - p_e), where p_e is the agreement two
    raters would reach by chance given how often each says "yes". None when p_e = 1 (both raters
    gave a single, identical label to everything: chance explains all agreement)."""
    n = len(human)
    if n == 0:
        return None
    po = sum(h == j for h, j in zip(human, judge)) / n
    ph, pj = sum(human) / n, sum(judge) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    return None if abs(1 - pe) < 1e-12 else (po - pe) / (1 - pe)


def labels_complete(labels_path: Path, item_ids: list[str]) -> tuple[bool, str]:
    if not labels_path.exists():
        return False, f"{labels_path} does not exist"
    with open(labels_path, newline="") as f:
        rows = list(csv.DictReader(f))
    got = {r.get("item_id"): (r.get("label") or "").strip() for r in rows}
    missing = [i for i in item_ids if got.get(i) not in LABELS]
    extra = set(got) - set(item_ids)
    if missing:
        return False, f"{len(missing)} of {len(item_ids)} items have no valid label ({', '.join(LABELS)})"
    if extra:
        return False, f"labels file has {len(extra)} unknown item ids"
    return True, "ok"


def percentile(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 2) if xs else None


# ---------------------------------------------------------------- commands


def cmd_sample(s: Settings) -> int:
    js = s.eval.judge_select
    v = js.version
    out = [vpath("sample", v, "csv"), vpath("items", v, "jsonl"), vpath("items_key", v, "csv"),
           vpath("manifest", v, "json")]
    refuse_overwrite(*out)
    cand, caps, checks = load_candidates(s)
    sample, notes = sample_events(cand, js, js.seed)
    for line in summary_lines(sample, cand, notes, js.short_s):
        log.info(line)
    items, key = build_items(sample, caps, js.min_overlap_s, js.seed)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["event_id", "video_id", "event_idx", "category", "start", "end", "duration", "sentence", "label"]
    with open(out[0], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in sample:
            w.writerow([r["event_id"], r["video_id"], r["event_idx"], r["category"], r["start"], r["end"],
                        round(r["duration"], 3), r["sentence"], r["label"] or "normal_video"])
    out[1].write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items))
    with open(out[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "event_id", "model_tag"])
        w.writeheader()
        w.writerows(key)
    failed_windows = sum(it["captions"].count("(captioning failed)") for it in items)
    write_json_atomic({
        "version": v, "created_by": "anveshan.eval.judge_select sample", "git": git_info(), "seed": js.seed,
        "config": js.model_dump(mode="json"), "captioning_models": model_tags(s),
        "sentence_labels": {
            "file": str(js.sentence_labels.relative_to(ROOT)), "sha256": file_sha256(js.sentence_labels),
            "provenance": "Labelled by Claude Code (claude-opus-5-5) from the sentence text only, in-session, "
                          "without any API call, using the Step 1a rule of docs/prompts/"
                          "stage3a-judge-selection-prompt.md: `crime` only if the wording describes the "
                          "abnormal act itself; build-up and aftermath are `other`.",
        },
        "sample_notes": notes,
        "items_with_failed_windows": sum("(captioning failed)" in it["captions"] for it in items),
        "failed_windows_shown": failed_windows,
        "uca_checks": {k: checks[k] for k in ("events_used", "clipped_to_video", "excluded_end_le_start")},
        "files": {p.name: file_sha256(p) for p in out[:3]},
    }, out[3])
    log.info("wrote %s", ", ".join(str(p.relative_to(ROOT)) for p in out))
    log.info("%d items (%d events x %d models); %d items show a failed window", len(items), len(sample),
             len(caps), sum("(captioning failed)" in it["captions"] for it in items))
    return 0


def clip_for_event(s: Settings, it: dict) -> Path:
    from anveshan.caption.clips import Window, preview_clip_path

    W, S = (float(x) for x in s.eval.judge_select.grid.split("/"))
    w = Window(it["video_id"], it["event_idx"], it["clip_start"], it["clip_end"], False)
    return preview_clip_path(s.paths.clips / "judge", grid_tag(W, S), w)


def build_event_clips(s: Settings, items: list[dict]) -> None:
    """One source-fps clip per event covering its overlapping windows (shared by both of its items),
    cut with the Stage 2 viewer's preview-clip writer."""
    from anveshan.caption.clips import Window, build_preview_clips

    js = s.eval.judge_select
    W, S = (float(x) for x in js.grid.split("/"))
    paths = {e.video_id: e.path for e in load_videos(s, "dev")}
    wm = s.captioning.windows_from
    by_video: dict[str, dict[int, Window]] = defaultdict(dict)
    for it in items:
        dur = json.loads((video_dir(s, it["video_id"], wm) / "meta.json").read_text())["duration"]
        by_video[it["video_id"]][it["event_idx"]] = Window(
            it["video_id"], it["event_idx"], it["clip_start"], it["clip_end"], it["clip_end"] >= dur - 1e-3)
    for vid, wins in sorted(by_video.items()):
        build_preview_clips(paths[vid], list(wins.values()), s.paths.clips / "judge", grid_tag(W, S))


def cmd_label(s: Settings) -> int:
    from anveshan.eval.judge_label_page import render_page

    v = s.eval.judge_select.version
    items = load_items(v)
    build_event_clips(s, items)
    out_dir = labeling_dir(s)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt(s.judge.prompt_version)
    page_items = [page_item(s, it, out_dir) for it in items]
    html = render_page(page_items, v, guide=_guide_text(prompt.system))
    out = out_dir / "label.html"
    out.write_text(html)
    missing = sum(p["clip"] is None for p in page_items)
    log.info("label page: %d items -> %s%s", len(page_items), out, f" ({missing} without clip)" if missing else "")
    return 0


def page_item(s: Settings, it: dict, out_dir: Path) -> dict:
    """What a labelling page shows for one item: blinded content plus its event clip (relative path)."""
    clip = clip_for_event(s, it)
    return {
        "id": it["item_id"], "sentence": it["sentence"],
        "time": f"{fmt_ref_time(it['start'])}–{fmt_ref_time(it['end'])}",
        "video": f"{it['category']} · {it['video_id']}",
        "clip": os.path.relpath(clip, out_dir) if clip.exists() else None,
        "offset": round(it["start"] - it["clip_start"], 2), "evdur": round(it["end"] - it["start"], 2),
        "clip_span": f"{fmt_ref_time(it['clip_start'])}–{fmt_ref_time(it['clip_end'])}",
        "captions": it["captions"],
    }


# ---------------------------------------------------------------- blind re-label


def select_relabel(ids: list[str], human: dict[str, str], judged: dict[str, dict[str, bool | None]],
                   control_ratio: float, seed: int) -> tuple[list[str], list[str], list[str]]:
    """Pick items for the blind re-label pass.

    disputed: any judge disagrees with the v1 label, gave no answer, or v1 was "unsure".
    controls: a seeded random subset of the rest (every judge agreed with v1), round(ratio * disputed)
    of them, so a re-label can move agreement down as well as up.
    Returns (disputed, controls, page order); the order is shuffled so the two groups are mixed.
    """
    disputed, agreed = [], []
    for i in ids:
        h = human[i]
        answers = [j.get(i) for j in judged.values()]
        if h == "unsure" or any(a is None or a != (h == "described") for a in answers):
            disputed.append(i)
        else:
            agreed.append(i)
    rng = random.Random(seed)
    controls = sorted(rng.sample(agreed, min(len(agreed), round(control_ratio * len(disputed)))))
    order = disputed + controls
    rng.shuffle(order)
    return disputed, controls, order


def relabel_stats(rows: list[dict]) -> dict:
    """Blind-pass changes vs v1, and blind -> final changes after the reveal, per group."""
    out = {}
    for g in ("disputed", "control"):
        sub = [r for r in rows if r.get("group") == g]
        out[g] = {
            "n": len(sub),
            "blind_vs_v1": sum(r["blind_label"] != r["v1_label"] for r in sub),
            "final_vs_blind": sum(r["final_label"] != r["blind_label"] for r in sub),
            "final_vs_v1": sum(r["final_label"] != r["v1_label"] for r in sub),
        }
    return out


def cmd_relabel(s: Settings, args) -> int:
    from anveshan.eval.judge_relabel_page import render_relabel_page

    js, cfg = s.eval.judge_select, s.judge
    items = load_items(js.version)
    ids = [it["item_id"] for it in items]
    v1_path = vpath("labels", js.labels_version, "csv")
    ok, why = labels_complete(v1_path, ids)
    if not ok:
        log.error("relabel needs complete labels to compare against: %s", why)
        return 1
    out_path = vpath("labels", js.relabel_version, "csv")
    if out_path.exists():
        log.error("%s already exists (immutable); bump eval.judge_select.relabel_version", out_path)
        return 1
    run_dir = resolve_run_dir(s, args.run) if args.run else latest_run_dir(s)
    if run_dir is None or not (run_dir / "run_manifest.json").exists():
        log.error("no judge run folder found (%s)", run_dir)
        return 1
    with open(v1_path, newline="") as f:
        v1 = {r["item_id"]: {"label": r["label"].strip(), "note": (r.get("note") or "").strip()}
              for r in csv.DictReader(f)}
    r1 = {}
    for m in cfg.models:
        res = load_results(run_dir, m.label, "r1")
        if any(i not in res for i in ids):
            log.error("%s: run 1 in %s lacks items; use a full run", m.label, run_dir.name)
            return 1
        r1[m.label] = res
    judged = {lab: {i: (res[i]["output"] or {}).get("described") if res[i].get("output") else None for i in ids}
              for lab, res in r1.items()}
    disputed, controls, order = select_relabel(ids, {i: v1[i]["label"] for i in ids}, judged,
                                               js.relabel_control_ratio, js.seed + 2)
    out_dir = labeling_dir(s)
    by_id = {it["item_id"]: it for it in items}
    build_event_clips(s, [by_id[i] for i in order])
    page = []
    for i in order:
        p = page_item(s, by_id[i], out_dir)
        p.update(group="disputed" if i in disputed else "control", v1_label=v1[i]["label"], v1_note=v1[i]["note"],
                 judges=[{"label": lab, "described": (res[i].get("output") or {}).get("described"),
                          "matched_event": (res[i].get("output") or {}).get("matched_event"),
                          "reason": (res[i].get("output") or {}).get("reason") or res[i].get("error") or ""}
                         for lab, res in r1.items()])
        page.append(p)
    kept = [{"id": i, "v1_label": v1[i]["label"], "v1_note": v1[i]["note"]} for i in ids if i not in set(order)]
    out = out_dir / "relabel.html"
    out.write_text(render_relabel_page(page, kept, js.relabel_version))
    log.info("relabel page: %d items (%d disputed + %d controls, mixed), %d kept from v1, judges from %s -> %s",
             len(page), len(disputed), len(controls), len(kept), run_dir.name, out)
    log.info("download labels_v%d.csv from the page and move it to %s", js.relabel_version, out_path)
    return 0


def _guide_text(system: str) -> str:
    """The exact "Described" definition paragraph from the judge prompt, so both see the same rule."""
    for para in system.split("\n\n"):
        if para.startswith('"Described" means'):
            return para
    raise ValueError("judge prompt lacks the 'Described' definition paragraph")


def cmd_run(s: Settings, args) -> int:
    js, cfg = s.eval.judge_select, s.judge
    items = [to_judge_item(it) for it in load_items(js.version)]
    if args.limit:
        items = items[: args.limit]
    judges = args.judges or [m.id for m in cfg.models]
    runs = ["", "r2"][: args.runs]
    prompt = load_prompt(cfg.prompt_version)
    # Upper-bound estimate: ~3.5 chars/token, no prompt-cache discount, 100 output tokens per call.
    est = 0.0
    for jid in judges:
        m = cfg.model(jid)
        n_in = sum(len(prompt.system) + len(prompt.render_user(i)) for i in items) / 3.5
        est += len(runs) * (n_in * m.price_input_per_mtok + len(items) * 100 * m.price_output_per_mtok) / 1e6
    log.info("%d items x %d judges x %d runs; estimated cost <= $%.3f", len(items), len(judges), len(runs), est)
    if est > cfg.cost_confirm_usd and not args.yes:
        log.error("estimate above judge.cost_confirm_usd=%.2f; re-run with --yes", cfg.cost_confirm_usd)
        return 1
    run_dir = Path(args.run_dir)  # main() creates it under runs/judge/selection/prompt_v<N>/
    for jid in judges:
        judge = make_judge(s, jid)
        m = cfg.model(jid)
        for tag in runs:
            name = f"results_{m.label}_{tag or 'r1'}.jsonl"
            progress = Progress(f"{m.label} {tag or 'r1'}", len(items))
            results = judge_all(judge, items, run_tag=tag, concurrency=cfg.concurrency, progress=progress)
            (run_dir / name).write_text("".join(json.dumps(asdict(r)) + "\n" for r in results))
    write_json_atomic({"stage": "run", "git": git_info(), "judges": judges, "runs": [t or "r1" for t in runs],
                       "limit": args.limit, "judge_config": cfg.model_dump(mode="json"),
                       "judge_prompt": {"version": prompt.version, "sha256": prompt.sha256},
                       "items_sha256": file_sha256(vpath("items", js.version, "jsonl")),
                       "packages": package_versions(PACKAGES)}, run_dir / "run_manifest.json")
    log.info("results in %s (not summarised until labels are complete: run `report`)", run_dir)
    return 0


class Progress:
    """Logs progress and token totals every 10 items: never answers, so nobody peeks before labelling."""

    def __init__(self, label: str, n: int):
        self.label, self.n, self.done, self.tot = label, n, 0, Counter()

    def __call__(self, r: JudgeResult) -> None:
        self.done += 1
        self.tot.update(calls=0 if r.cache_hit else len(r.attempts), hits=int(r.cache_hit), failed=int(not r.ok),
                        input=r.input_tokens, cache_read=r.cache_read_tokens, cache_write=r.cache_write_tokens,
                        output=r.output_tokens)
        if self.done % 10 == 0 or self.done == self.n:
            t = self.tot
            log.info("%s: %d/%d · calls %d · cache hits %d · failed %d · tokens in %d / cache read %d"
                     " / cache write %d / out %d", self.label, self.done, self.n, t["calls"], t["hits"],
                     t["failed"], t["input"], t["cache_read"], t["cache_write"], t["output"])


def selection_root(s: Settings) -> Path:
    """runs/judge/selection/: one prompt_v<N>/ folder of runs per judge prompt, plus labeling/."""
    return s.paths.runs / "judge" / "selection"


def labeling_dir(s: Settings) -> Path:
    """label.html, relabel.html and the shared log of sample/label/relabel/report."""
    return selection_root(s) / "labeling"


def latest_run_dir(s: Settings) -> Path | None:
    runs = [p for p in selection_root(s).glob("prompt_v*/*") if (p / "run_manifest.json").exists()]
    return max(runs, key=lambda p: p.name) if runs else None  # names start with the timestamp


def resolve_run_dir(s: Settings, run: str) -> Path:
    """`--run` takes a path or a bare run-folder name; a bare name is looked up under runs/judge/selection/prompt_v*/."""
    p = Path(run)
    if p.exists():
        return p
    hits = list(selection_root(s).glob(f"prompt_v*/{run}"))
    if len(hits) != 1:
        raise SystemExit(f"run {run!r}: {len(hits)} matches under {selection_root(s)}")
    return hits[0]


def load_results(run_dir: Path, label: str, tag: str) -> dict[str, dict]:
    p = run_dir / f"results_{label}_{tag}.jsonl"
    if not p.exists():
        return {}
    return {r["item_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}


def evaluate_judge(m, items: list[dict], key: dict[str, str], human: dict[str, dict], r1: dict, r2: dict,
                   cfg, js) -> dict:
    """All per-judge numbers for the report (run 1 is primary; run 2 only for self-consistency)."""
    tags = sorted(set(key.values()))
    ids = [it["item_id"] for it in items]
    failed = [i for i in ids if not (r1.get(i) or {}).get("output")]
    scored = [i for i in ids if human[i]["label"] != "unsure" and i not in failed]
    H = [human[i]["label"] == "described" for i in scored]
    J = [bool(r1[i]["output"]["described"]) for i in scored]
    agree, n = agreement(H, J)
    conf = confusion(H, J)
    by_model = {}
    for t in tags:
        sub = [k for k, i in enumerate(scored) if key[i] == t]
        c = confusion([H[k] for k in sub], [J[k] for k in sub])
        by_model[t] = {"lenient": c["lenient"], "strict": c["strict"], "n": len(sub)}
    # A lenient error on model A's items and a strict error on model B's items both make A look
    # better relative to B, so "errors favouring A" = lenient(A) + strict(B).
    favour = {}
    if len(tags) == 2:
        a, b = tags
        favour = {a: by_model[a]["lenient"] + by_model[b]["strict"], b: by_model[b]["lenient"] + by_model[a]["strict"]}
    both = [i for i in ids if (r1.get(i) or {}).get("output") and (r2.get(i) or {}).get("output")]
    same = sum(r1[i]["output"]["described"] == r2[i]["output"]["described"] for i in both)
    calls = [r for rr in (r1, r2) for r in rr.values()]
    lat = [a["latency_s"] for r in calls for a in r["attempts"] if "latency_s" in a]
    cost = sum(cost_usd(r, m) for r in calls)
    n_calls = sum(len(r["attempts"]) for r in calls)
    per_call = cost / n_calls if n_calls else 0.0
    return {
        "judge": m.id, "label": m.label, "n_items": len(ids), "n_unsure": sum(human[i]["label"] == "unsure" for i in ids),
        "failed_r1": failed, "failed_r2": [i for i in ids if not (r2.get(i) or {}).get("output")] if r2 else [],
        "scored": scored, "agree": agree, "n": n, "agreement": agree / n if n else None,
        "kappa": cohen_kappa(H, J), "confusion": conf, "by_model": by_model, "favour": favour,
        "consistency_same": same, "consistency_n": len(both), "consistency": same / len(both) if both else None,
        "retries": sum(r["retries"] for r in calls), "cost_usd": cost, "calls": n_calls, "cost_per_call": per_call,
        "projection_std": per_call * js.projection_calls, "projection_batch": per_call * js.projection_calls * cfg.batch_discount,
        "latency_p50": percentile(lat, 50), "latency_p99": percentile(lat, 99),
        "tokens": {k: sum(r[k] for r in calls) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")},
        "yes_rate": sum(J) / len(J) if J else None,
    }


def recommend(res: list[dict], js) -> tuple[str, list[str]]:
    """The stated rule, applied mechanically; printed, never acted on."""
    flags = []
    for r in res:
        f = r["favour"]
        if f:
            hi, lo = max(f.values()), min(f.values())
            if hi > js.bias_ratio * lo:
                side = max(f, key=f.get)
                flags.append(f"{r['label']}: errors favour {side} captions {hi} to {lo} (> {js.bias_ratio:g} to 1)")
        if r["consistency"] is not None and r["consistency"] < js.consistency_floor:
            flags.append(f"{r['label']}: self-consistency {r['consistency']:.1%} < {js.consistency_floor:.0%}")
        if r["failed_r1"] or r["failed_r2"]:
            flags.append(f"{r['label']}: {len(r['failed_r1'])} failed item(s) in run 1, {len(r['failed_r2'])} in run 2")
    if res and all((r["agreement"] or 0) < js.agreement_floor for r in res):
        flags.append(f"all judges agree with the labels on < {js.agreement_floor:.0%} of items: rework the judge "
                     "prompt and re-check it on a fresh sample (sample_v2), not on these 40 events")
    if len(res) < 2:
        return (f"only one judge: {res[0]['label']}" if res else "no judges"), flags
    ranked = sorted(res, key=lambda r: (r["kappa"] if r["kappa"] is not None else -9), reverse=True)
    best, other = ranked[0], ranked[1]
    if abs(best["agree"] - other["agree"]) <= js.tie_items:
        cheap = min(ranked[:2], key=lambda r: r["projection_std"])
        why = (f"agreement within {js.tie_items} items ({best['agree']} vs {other['agree']} of {best['n']}): "
               f"prefer the cheaper judge")
        return f"{cheap['label']} ({why}; higher kappa: {best['label']})", flags
    return f"{best['label']} (higher kappa: {_k(best['kappa'])} vs {_k(other['kappa'])})", flags


def _k(x):
    return "n/a" if x is None else f"{x:.3f}"


def _pct(a, n):
    return f"{a}/{n} ({a / n:.1%})" if n else "n/a"


def cmd_report(s: Settings, args) -> int:
    js, cfg = s.eval.judge_select, s.judge
    v = js.version
    lv = args.labels or js.labels_version
    items = load_items(v)
    ids = [it["item_id"] for it in items]
    labels_path = vpath("labels", lv, "csv")
    ok, why = labels_complete(labels_path, ids)
    if not ok:
        # Guard against peeking: no judge output is read or summarised before the labels are complete.
        log.error("report refused: %s. Label all %d items in runs/judge/selection/labeling/label.html, download "
                  "labels_v%d.csv and move it to %s", why, len(ids), lv, labels_path)
        return 2
    run_dir = resolve_run_dir(s, args.run) if args.run else latest_run_dir(s)
    if run_dir is None:
        log.error("no judge run found under runs/judge/selection; run `run` first")
        return 1
    if not (run_dir / "run_manifest.json").exists():
        log.error("%s is not a judge run folder (no run_manifest.json)", run_dir)
        return 1
    with open(labels_path, newline="") as f:
        label_rows = list(csv.DictReader(f))
    human = {r["item_id"]: {"label": r["label"].strip(), "note": (r.get("note") or "").strip()} for r in label_rows}
    # labels from the blind re-label page carry blind/final columns: report how the reveal moved them
    rstats = relabel_stats(label_rows) if label_rows and "blind_label" in label_rows[0] else None
    # report files for labels other than the items version get a suffix, so v1's report is never overwritten
    sfx = "" if lv == v else f"_labels_v{lv}"
    with open(vpath("items_key", v, "csv"), newline="") as f:
        key = {r["item_id"]: r["model_tag"] for r in csv.DictReader(f)}
    by_id = {it["item_id"]: it for it in items}
    res = []
    for m in cfg.models:
        r1, r2 = load_results(run_dir, m.label, "r1"), load_results(run_dir, m.label, "r2")
        if not r1:
            log.warning("no results for %s in %s", m.label, run_dir)
            continue
        missing = [i for i in ids if i not in r1]
        if missing:
            log.error("%s: run 1 lacks %d items (a --limit run?); run the full set first", m.label, len(missing))
            return 1
        res.append((m, r1, r2, evaluate_judge(m, items, key, human, r1, r2, cfg, js)))
    if not res:
        return 1
    rec, flags = recommend([x[3] for x in res], js)
    # the prompt the run actually used (config may have moved on to a newer version since)
    run_prompt = json.loads((run_dir / "run_manifest.json").read_text()).get("judge_prompt") or {}
    prompt = load_prompt(run_prompt.get("version", cfg.prompt_version))
    # disagreements: every item where a judge (run 1) disagrees with a non-unsure human label
    dis = []
    for m, r1, _, ev in res:
        for i in ev["scored"]:
            j = r1[i]["output"]
            h = human[i]["label"] == "described"
            if bool(j["described"]) != h:
                it = by_id[i]
                dis.append({"judge": m.label, "item_id": i, "event_id": it["event_id"], "caption_model": key[i],
                            "direction": "lenient" if j["described"] else "strict", "sentence": it["sentence"],
                            "my_label": human[i]["label"], "my_note": human[i]["note"],
                            "judge_described": j["described"], "matched_event": j["matched_event"],
                            "judge_reason": j["reason"], "captions": it["captions"]})
    with open(run_dir / f"disagreements{sfx}.csv", "w", newline="") as f:
        cols = ["judge", "item_id", "event_id", "caption_model", "direction", "sentence", "my_label", "my_note",
                "judge_described", "matched_event", "judge_reason", "captions"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(dis)
    md = render_report([x[3] for x in res], dis, rec, flags, human, js, cfg, run_dir, lv, rstats, prompt.version)
    (run_dir / f"report{sfx}.md").write_text(md)
    files = [vpath(n, v, e) for n, e in (("sample", "csv"), ("items", "jsonl"), ("items_key", "csv"))] + [labels_path]
    write_json_atomic({
        "git": git_info(), "run_dir": str(run_dir.relative_to(ROOT)) if run_dir.is_relative_to(ROOT) else str(run_dir),
        "config": {"judge": cfg.model_dump(mode="json"), "judge_select": js.model_dump(mode="json")},
        "judge_models": [m.id for m, *_ in res], "judge_prompt": {"version": prompt.version, "sha256": prompt.sha256},
        "files": {p.name: file_sha256(p) for p in files},
        "sentence_labels_sha256": file_sha256(js.sentence_labels),
        "packages": package_versions(PACKAGES), "recommendation": rec, "flags": flags,
    }, run_dir / f"manifest{sfx}.json")
    print(md)
    return 0


def render_report(res, dis, rec, flags, human, js, cfg, run_dir, labels_version, rstats=None,
                  prompt_version=None) -> str:
    L = ["# Caption judge selection", "", (f"Run: `{run_dir.name}`. Prompt: `docs/prompts/judge_v{prompt_version}.md`. "
         f"Labels: `eval/judge/labels_v{labels_version}.csv`. "
         "Run 1 answers are scored; run 2 is used only for self-consistency."), ""]
    if rstats:
        d, c = rstats["disputed"], rstats["control"]
        L += [("**Blind re-label.** Re-labelled items are scored on the blind answer (given before seeing any judge). "
              "Disputed = a judge disagreed with v1; controls = all judges agreed with v1, mixed in unmarked."), "",
              "| group | items | blind ≠ v1 | final ≠ blind (after the reveal) | final ≠ v1 |", "|---|---|---|---|---|",
              f"| disputed | {d['n']} | {d['blind_vs_v1']} | {d['final_vs_blind']} | {d['final_vs_v1']} |",
              f"| control | {c['n']} | {c['blind_vs_v1']} | {c['final_vs_blind']} | {c['final_vs_v1']} |", "",
              ("Changes on controls show how much labels drift on a second look regardless of the judges; "
              "final ≠ blind shows how often a judge's reason changed my mind."), ""]
    n_unsure = res[0]["n_unsure"]
    L += [(f"**Unsure:** {n_unsure} of {res[0]['n_items']} items were marked Unsure and are left out of agreement, "
          "kappa and the confusion matrix."), "",
          ("**Cohen's kappa** is agreement corrected for chance: 0 = no better than a rater that guesses with the "
          "same yes-rate, 1 = perfect. If most items are \"described\", a judge that always says yes gets high raw "
          "agreement but kappa near 0."), "",
          ("| judge | agreement | kappa | lenient | strict | self-consistency | failed (r1/r2) | cost of this task | "
          f"projected {js.projection_calls} calls (std / batch) | latency p50 / p99 (s) |"),
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['label']} | {_pct(r['agree'], r['n'])} | {_k(r['kappa'])} | {r['confusion']['lenient']} | "
                 f"{r['confusion']['strict']} | {_pct(r['consistency_same'], r['consistency_n'])} | "
                 f"{len(r['failed_r1'])}/{len(r['failed_r2'])} | ${r['cost_usd']:.4f} | "
                 f"${r['projection_std']:.2f} / ${r['projection_batch']:.2f} | {r['latency_p50']} / {r['latency_p99']} |")
    L += [""]
    for r in res:
        c = r["confusion"]
        L += [f"## {r['label']} (`{r['judge']}`)", "",
              "Confusion matrix (rows: my label, columns: judge):", "",
              "| | judge: described | judge: not described |", "|---|---|---|",
              f"| me: described | {c['both_yes']} | {c['strict']} (too strict) |",
              f"| me: not described | {c['lenient']} (too lenient) | {c['both_no']} |", "",
              (f"Judge yes-rate: {r['yes_rate']:.1%}. Retries on invalid output: {r['retries']}. "
              f"Tokens: {r['tokens']}. Calls: {r['calls']} (${r['cost_per_call']:.5f}/call)."), "",
              "Errors by captioning model (unblinded):", "", "| captions by | items scored | too lenient | too strict |",
              "|---|---|---|---|"]
        for t, b in r["by_model"].items():
            L.append(f"| {t} | {b['n']} | {b['lenient']} | {b['strict']} |")
        if r["favour"]:
            L += ["", "Errors that make one model look better (lenient on its items + strict on the other's): "
                  + ", ".join(f"{t} {n}" for t, n in r["favour"].items()) + ". With few errors this ratio is noisy."]
        if r["failed_r1"]:
            L += ["", f"Failed items (run 1): {', '.join(r['failed_r1'])}"]
        L.append("")
    L += ["## Recommendation (rule applied mechanically; not acted on)", "",
          (f"Rule: prefer the higher kappa; if agreement is within {js.tie_items} items, prefer the cheaper judge. "
          f"Flag errors favouring one captioning model by more than {js.bias_ratio:g} to 1, self-consistency below "
          f"{js.consistency_floor:.0%}, and agreement below {js.agreement_floor:.0%} for all judges."), "",
          f"**Recommended: {rec}**", ""]
    L += [f"- FLAG: {f}" for f in flags] or ["- no flags"]
    L += ["", f"## Disagreements ({len(dis)})", ""]
    for d in dis:
        L += [f"### {d['judge']} · {d['item_id']} · {d['event_id']} · captions by {d['caption_model']} · too {d['direction']}",
              "", f"- Sentence: {d['sentence']}", f"- Me: {d['my_label']}" + (f" — note: {d['my_note']}" if d["my_note"] else ""),
              f"- Judge: described={d['judge_described']}, matched_event={d['matched_event']} — {d['judge_reason']}",
              "", "```", d["captions"], "```", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Choose the caption judge (sample, label, run, report).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample", help="Steps 1b-2: sample events and build blinded items")
    sub.add_parser("label", help="Step 3: build runs/judge/selection/labeling/label.html")
    r = sub.add_parser("run", help="Step 4: run every judge twice on all items")
    r.add_argument("--yes", action="store_true", help="confirm a run above judge.cost_confirm_usd")
    r.add_argument("--limit", type=int, help="only the first N items (smoke test)")
    r.add_argument("--judges", nargs="*", help="judge ids or labels (default: all in judge.models)")
    r.add_argument("--runs", type=int, default=2, choices=[1, 2], help="1 = skip the self-consistency run")
    r.add_argument("--run-dir", help=argparse.SUPPRESS)
    p = sub.add_parser("report", help="Step 6: report (refuses until labels are complete)")
    p.add_argument("--run", help="run folder (default: latest under runs/judge/selection)")
    p.add_argument("--labels", type=int, help="labels_v<N>.csv to score (default: eval.judge_select.labels_version)")
    rl = sub.add_parser("relabel", help="build runs/judge/selection/labeling/relabel.html (blind re-label, then reveal)")
    rl.add_argument("--run", help="run folder with the judge answers (default: latest under runs/judge/selection)")
    args = ap.parse_args(argv)
    s = load_settings()
    if s.eval.judge_select is None or s.judge is None or s.captioning is None:
        raise SystemExit("config needs judge:, eval.judge_select: and captioning: sections")
    if args.cmd == "run":
        run_dir = new_run_dir(s.paths.runs, run_folder("judge", "selection", f"prompt_v{s.judge.prompt_version}"))
        args._run_name = run_dir.name
        args.run_dir = args.run_dir or str(run_dir)
        _log_to(run_dir / "run.log")
        return cmd_run(s, args)
    # sample/label/relabel/report write their outputs to eval/judge or an existing run folder, so they
    # append to one shared log instead of each creating a run folder.
    log_dir = labeling_dir(s)
    log_dir.mkdir(parents=True, exist_ok=True)
    _log_to(log_dir / "judge_select.log")
    log.info("---- %s (git %s)", args.cmd, (git_info().get("commit") or "nogit")[:7])
    if args.cmd == "relabel":
        return cmd_relabel(s, args)
    return {"sample": cmd_sample, "label": cmd_label}.get(args.cmd, lambda s_: cmd_report(s_, args))(s)


def _log_to(path: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(), logging.FileHandler(path)):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("httpx", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


if __name__ == "__main__":
    sys.exit(main())
