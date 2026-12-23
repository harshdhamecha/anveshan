"""Stage 5a Part G: measure each tool on dev before any agent uses it.

    uv run python -m anveshan.eval.tool_eval run [--steps g1,g2,g4,g5,g3] [--run DIR] [--yes]
                                                 [--limit N] [--videos ID,...] [--gemini-settings NAME,...]

Every step writes results/<step>.json into one run folder (runs/tools/eval/dev/<ts_git>/; --run DIR adds to
an existing one) and summary.md is rebuilt from all the step results present.

- G1 regression: search_events returns exactly what index.search.search returns (and Stage 4's run did).
- G2 score calibration: does the reranker's top-1 score separate "the event is in this video" (Stage 4
  correct top-1) from "it isn't" (the sentence searched in a video of another category)? AUROC >= the rule
  for both caption sets turns tools.search.show_score on.
- G3 zoom: yes/no questions from UCA sentences over their own span (positive), another span of the same
  video and another video's sentence over this span (negatives); three arms: captions only (a planner model
  reads get_timeline's text), zoom only (zoom_in's own code), and combined. Gemini calls are estimated first
  and refused above tools.eval.gemini_cost_confirm_usd without --yes. Qwen arms need the vLLM server.
- G4 tracks: fragmentation before/after joining, and how close track boundaries come to UCA boundaries
  compared with window edges (with a chance baseline: the same with GT times shifted at random).
- G5 output size and speed per tool, and the planner context estimate.

A step whose model server is down is recorded as skipped, never silently left out.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from anveshan.config import ROOT, Settings, load_settings
from anveshan.ingest.runlog import git_info, new_run_dir, run_folder, write_json_atomic

log = logging.getLogger("anveshan.eval.tool_eval")
STEPS = ("g1", "g2", "g4", "g5", "g3")
CHARS_PER_TOKEN = 4  # rough English estimate, labelled as such everywhere


# ---------------------------------------------------------------- metrics (tested)


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(a random positive scores above a random negative), ties count half (Mann-Whitney)."""
    if not pos or not neg:
        return float("nan")
    p, n = np.asarray(pos, float), np.asarray(neg, float)
    gt = (p[:, None] > n[None, :]).sum()
    eq = (p[:, None] == n[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(p) * len(n)))


def threshold_at_precision(pos: list[float], neg: list[float], target: float) -> dict | None:
    """The lowest threshold t with precision(score >= t) >= target (the most recall at that precision)."""
    best = None
    for t in sorted(set(pos) | set(neg), reverse=True):
        tp, fp = sum(x >= t for x in pos), sum(x >= t for x in neg)
        if tp + fp and tp / (tp + fp) >= target:
            best = {"threshold": t, "precision": tp / (tp + fp), "recall": tp / len(pos) if pos else float("nan")}
    return best


def combine(a: str, b: str, rule: str) -> str:
    """Arm C: zoom-first (B unless B is unclear, then A), and, or."""
    if rule == "zoom-first":
        return a if b == "unclear" else b
    if rule == "and":
        return "yes" if a == "yes" and b == "yes" else ("no" if "no" in (a, b) else "unclear")
    if rule == "or":
        return "yes" if "yes" in (a, b) else ("no" if "no" in (a, b) else "unclear")
    raise ValueError(rule)


def merge_chunks(answers: list[str]) -> str:
    """A span split into several zooms: yes if any part says yes; unclear only if every part is unclear."""
    if "yes" in answers:
        return "yes"
    return "unclear" if all(x == "unclear" for x in answers) else "no"


def rescue_rate(a: list[str], b: list[str]) -> tuple[int, int]:
    """Positives: among items where A says no or unclear, how many B says yes. Returns (k, n)."""
    sel = [y for x, y in zip(a, b, strict=True) if x != "yes"]
    return sum(y == "yes" for y in sel), len(sel)


def false_yes_added(a: list[str], b: list[str]) -> tuple[int, int]:
    """Negatives: among items where A says no, how many B turns into yes. Returns (k, n)."""
    sel = [y for x, y in zip(a, b, strict=True) if x == "no"]
    return sum(y == "yes" for y in sel), len(sel)


def cluster_ci(values: list[float], groups: list[str], n_boot: int, seed: int) -> tuple[float, float, float]:
    """Mean and 95% percentile interval, resampling groups (videos) with replacement."""
    if not values:
        return float("nan"), float("nan"), float("nan")
    by: dict[str, list[float]] = {}
    for v, g in zip(values, groups, strict=True):
        by.setdefault(g, []).append(v)
    keys = sorted(by)
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    s, c = sums[idx].sum(1), cnts[idx].sum(1)
    boot = s[c > 0] / c[c > 0]
    return float(np.mean(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired_diff_ci(a: list[float], b: list[float], groups: list[str], n_boot: int, seed: int):
    """b - a on the same items, resampling videos."""
    return cluster_ci([y - x for x, y in zip(a, b, strict=True)], groups, n_boot, seed)


# ---------------------------------------------------------------- shared


@dataclass
class Env:
    s: Settings
    run: Path
    conn: object
    emb: object
    args: argparse.Namespace
    events: pl.DataFrame | None = None

    def result(self, step: str, obj: dict) -> None:
        d = self.run / "results"
        d.mkdir(exist_ok=True)
        write_json_atomic(obj, d / f"{step}.json")


def dev_events(env: Env) -> pl.DataFrame:
    if env.events is None:
        from anveshan.eval.caption_metrics import load_events

        env.events = load_events(env.s)[0]
    return env.events


def reachable(url: str) -> bool:
    import httpx

    try:
        return httpx.get(url.rstrip("/") + "/models", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def video_ctx(env: Env, vision: str, video: str, reranker):
    from anveshan.tools.context import ToolContext

    return ToolContext(env.s, env.conn, env.s.tools.eval.split, vision, video, env.emb, reranker)


def pct(x, d: int = 1) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{d}f}%"


def ci_txt(m, lo, hi) -> str:
    return f"{pct(m)} [{pct(lo)}, {pct(hi)}]"


# ---------------------------------------------------------------- G1 regression


async def g1(env: Env) -> dict:
    from anveshan.index import search as S
    from anveshan.index.rerank import default_reranker
    from anveshan.tools.errors import InfraError
    from anveshan.tools.registry import call_tool

    s, ev = env.s, dev_events(env)
    reranker = default_reranker(s, env.conn, None)
    st4 = pl.read_parquet(s.tools.eval.stage4_eval_run / "outcomes.parquet").filter(
        (pl.col("scope") == "video") & (pl.col("window_set") == "gated") & (pl.col("variant") == "default"))
    out = {"reranker": reranker.model_id if reranker else None, "k": s.tools.search.k, "visions": {},
           "calls": []}
    for vision in s.models.vision:
        ctxs: dict[str, object] = {}
        tag = getattr(s.captioning, vision).tag
        ref4 = {r["event_id"]: r["top"][: s.tools.search.k] for r in st4.filter(pl.col("model") == vision).iter_rows(named=True)}
        n = live = st4_match = st4_n = 0
        mism = []
        try:
            for e in ev.iter_rows(named=True):
                ctx = ctxs.setdefault(e["video_id"], video_ctx(env, vision, e["video_id"], reranker))
                o = await call_tool(ctx, "search_events", {"query": e["sentence"]})
                got = [h.event_key for h in o.result.hits]
                ref = [h.event_key for h in S.search(env.conn, s, env.emb.query_vector(e["sentence"]), caption_tag=tag,
                                                     video_id=e["video_id"], window_set=s.tools.window_set,
                                                     k=s.tools.search.k, collapse=True, reranker=reranker,
                                                     query_text=e["sentence"])]
                n += 1
                live += got == ref
                if got != ref:
                    mism.append({"event_id": e["event_id"], "tool": got, "index": ref})
                if e["event_id"] in ref4:
                    st4_n += 1
                    st4_match += got == list(ref4[e["event_id"]])
                rec = ctx.trace[-1]
                out["calls"].append({"tool": "search_events", "vision": vision, "chars": len(o.text),
                                     "latency_s": rec["latency_s"]})
        except InfraError as e:
            out["visions"][vision] = {"skipped": f"infrastructure: {e}"}
            continue
        out["visions"][vision] = {"caption_tag": tag, "queries": n, "equal_to_index_search": live,
                                  "equal_to_stage4_top_k": st4_match, "stage4_compared": st4_n, "mismatches": mism[:10]}
    return out


# ---------------------------------------------------------------- G2 score calibration


async def g2(env: Env) -> dict:
    from anveshan.eval.caption_metrics import load_captions, model_tags
    from anveshan.eval.retrieval import gated_items, gated_labels, run_setting
    from anveshan.index.rerank import RerankerUnavailable, default_reranker
    from anveshan.tools.search import search_hits

    s, cfg = env.s, env.s.tools.eval
    reranker = default_reranker(s, env.conn, True)
    events, caps = dev_events(env), load_captions(s)
    labels, missing = gated_labels(s, events, caps, gated_items(s, events, caps))
    tags = model_tags(s)
    cats = dict(zip(events["video_id"], events["category"], strict=False))
    vids = sorted(cats)
    rng = np.random.default_rng(cfg.seed)
    other = {}
    for e in events.iter_rows(named=True):
        pool = [v for v in vids if cats[v] != e["category"]]
        other[e["event_id"]] = pool[int(rng.integers(len(pool)))]
    out = {"reranker": reranker.model_id, "rule": cfg.auroc_rule, "precision_target": cfg.precision_target,
           "labels_missing": missing, "tags": {}}
    server = reachable(s.index.rerank.models[reranker.model_id].base_url)
    for m in s.models.vision:
        outs = run_setting(env.conn, s, env.emb, labels[m], tags[m], scope="video", window_set=s.tools.window_set,
                           collapse=True, k=s.tools.search.k, reranker=reranker)
        top = {o.event_id: o.hits[0] for o in outs if o.hits}
        pos = [o.event_id for o in outs if o.described and o.rank_group == 1]
        wrong = [o.event_id for o in outs if o.described and o.rank_group != 1]
        undesc = [o.event_id for o in outs if not o.described]
        r = {"n_positive": len(pos), "pos_rerank": [top[i].rerank_score for i in pos],
             "pos_cosine": [top[i].score for i in pos],
             "context_top1_wrong_rerank": [top[i].rerank_score for i in wrong if i in top],
             "context_undescribed_rerank": [top[i].rerank_score for i in undesc if i in top]}
        # free context (no server): correct top-1 vs wrong top-1 among described events, same video
        r["context_auroc_correct_vs_wrong_top1"] = auroc(r["pos_rerank"], r["context_top1_wrong_rerank"])
        try:
            neg_r, neg_c = [], []
            for e in events.iter_rows(named=True):
                hits = search_hits(env.conn, s, env.emb, reranker, tags[m], e["sentence"], video_id=other[e["event_id"]],
                                   after=None, before=None, k=1, window_set=s.tools.window_set)
                if hits:
                    neg_r.append(hits[0].rerank_score)
                    neg_c.append(hits[0].score)
            r.update(neg_rerank=neg_r, neg_cosine=neg_c, auroc_rerank=auroc(r["pos_rerank"], neg_r),
                     auroc_cosine=auroc(r["pos_cosine"], neg_c),
                     threshold=threshold_at_precision(r["pos_rerank"], neg_r, cfg.precision_target))
        except RerankerUnavailable as e:
            r["skipped"] = f"reranker unreachable ({'server down' if not server else e}): negatives need new pairs"
        out["tags"][m] = r
    ok = [t.get("auroc_rerank") for t in out["tags"].values()]
    out["show_score"] = bool(ok) and all(x is not None and not math.isnan(x) and x >= cfg.auroc_rule for x in ok)
    out["rule_applied"] = ("skipped: show_score stays false" if any("skipped" in t for t in out["tags"].values())
                           else f"AUROC >= {cfg.auroc_rule} for both: show_score {'on' if out['show_score'] else 'off'}")
    return out


# ---------------------------------------------------------------- G4 tracks


def g4(env: Env) -> dict:
    from anveshan.tools.timeline import grid_windows
    from anveshan.tools.tracks import join_chains, track_infos
    from anveshan.tools.zoom import load_detections

    s, cfg, tc = env.s, env.s.tools.eval, env.s.tools.tracks
    ev = dev_events(env)
    ctx = video_ctx(env, s.models.vision[0], None, None)
    raw_len, chain_len, rows = [], [], []
    rng = np.random.default_rng(cfg.seed)
    for vid in sorted(set(ev["video_id"])):
        v = ctx.video(vid)
        trs = env.conn.execute("SELECT track_id, class_name, first_t, last_t FROM tracks WHERE video_id = %s AND "
                               "class_name = ANY(%s)", (vid, tc.person_classes)).fetchall()
        infos = track_infos(load_detections(str(ctx.perception_dir(vid) / "detections.parquet")), trs)
        w, h = ctx.frame_size(vid)
        chains = join_chains(infos, w, h, tc.join_gap_s, tc.join_dist_frac)
        raw_len += [x.length for x in infos]
        chain_len += [c[-1].last_t - c[0].first_t for c in chains]
        bounds = {"raw": sorted({b for x in infos for b in (x.first_t, x.last_t)}),
                  "joined": sorted({b for c in chains for b in (c[0].first_t, c[-1].last_t)})}
        edges = sorted({b for g in grid_windows(ctx, vid, v.duration_s) for b in (g.start, g.end)})
        for e in ev.filter(pl.col("video_id") == vid).iter_rows(named=True):
            for which, b in (("start", e["start"]), ("end", e["end"])):
                shifted = float(np.clip(b + rng.uniform(-30, 30), 0, v.duration_s))
                rows.append({"video_id": vid, "which": which, "b": b, "shifted": shifted, "edges": edges, **{
                    f"bounds_{k}": bb for k, bb in bounds.items()}})

    def frag(xs):
        a = np.asarray(xs)
        return {"count": int(a.size), "median_s": float(np.median(a)), "p90_s": float(np.percentile(a, 90)),
                "share_under_4s": float((a < 4).mean())}

    def near(b, xs):
        d = [abs(b - x) for x in xs if abs(b - x) <= cfg.boundary_window_s]
        return min(d) if d else None

    out = {"fragmentation": {"raw": frag(raw_len), "joined": frag(chain_len)},
           "boundary_window_s": cfg.boundary_window_s, "n_boundaries": len(rows), "boundaries": {}}
    for k in ("raw", "joined"):
        res = {}
        for label, key in (("gt", "b"), ("chance", "shifted")):
            dt = [near(r[key], r[f"bounds_{k}"]) for r in rows]
            dw = [min(abs(r[key] - x) for x in r["edges"]) for r in rows]
            has = [i for i, x in enumerate(dt) if x is not None]
            res[label] = {"share_with_track_boundary": len(has) / len(rows),
                          "median_track_dist_s": float(np.median([dt[i] for i in has])) if has else None,
                          "median_window_dist_s": float(np.median([dw[i] for i in has])) if has else None,
                          "share_track_closer": float(np.mean([dt[i] < dw[i] for i in has])) if has else None}
        out["boundaries"][k] = res
    return out


# ---------------------------------------------------------------- G5 output size and speed


async def g5(env: Env) -> dict:
    from anveshan.tools.registry import call_tool, tool_schemas

    s = env.s
    ev = dev_events(env)
    calls = []
    g1r = env.run / "results" / "g1.json"
    if g1r.exists():
        calls += json.loads(g1r.read_text())["calls"]
    for vision in s.models.vision:
        for vid in sorted(set(ev["video_id"])):
            ctx = video_ctx(env, vision, vid, None)
            dur = ctx.video(vid).duration_s
            for name, a in (("get_timeline", {"from_s": 0, "to_s": dur}), ("list_tracks", {"from_s": 0, "to_s": dur})):
                if name == "list_tracks" and vision != s.models.vision[0]:
                    continue  # tracks don't depend on the vision role
                o = await call_tool(ctx, name, a)
                calls.append({"tool": name, "vision": vision, "chars": len(o.text), "latency_s": ctx.trace[-1]["latency_s"]})
    g3r = env.run / "results" / "g3.json"
    zoom_chars = json.loads(g3r.read_text()).get("zoom_render_chars", []) if g3r.exists() else []
    calls += [{"tool": "zoom_in", "vision": "any", "chars": c, "latency_s": None} for c in zoom_chars]
    df = pl.DataFrame(calls)
    per = {}
    for t in df["tool"].unique().sort().to_list():
        d = df.filter(pl.col("tool") == t)
        ch = d["chars"].to_numpy()
        lat = d["latency_s"].drop_nulls().to_numpy()[1:]  # warm: the first call of each tool is dropped
        per[t] = {"n": int(d.height), "chars_p50": float(np.percentile(ch, 50)), "chars_p90": float(np.percentile(ch, 90)),
                  "tokens_p50_est": float(np.percentile(ch, 50)) / CHARS_PER_TOKEN,
                  "tokens_p90_est": float(np.percentile(ch, 90)) / CHARS_PER_TOKEN,
                  "latency_p50_s": float(np.percentile(lat, 50)) if lat.size else None,
                  "latency_p99_s": float(np.percentile(lat, 99)) if lat.size else None}
    if "zoom_in" not in per:  # no zoom ran: the render template with a 300-character evidence
        per["zoom_in"] = {"n": 0, "tokens_p90_est": (300 + 220) / CHARS_PER_TOKEN, "estimated_from_template": True}
    schema_tokens = len(json.dumps(tool_schemas(s, surface="agent", scoped=True))) / CHARS_PER_TOKEN
    worst = max(v["tokens_p90_est"] for v in per.values())
    call_tokens = 60  # the planner's own tool-call message per step
    est = 1500 + schema_tokens + 8 * (worst + call_tokens)
    return {"per_tool": per, "context_estimate": {"system": 1500, "schemas_est": schema_tokens, "steps": 8,
                                                  "worst_p90_output_est": worst, "call_tokens": call_tokens,
                                                  "total_est": est, "limit": 12000, "fits": est < 12000}}


# ---------------------------------------------------------------- G3 zoom


@dataclass(frozen=True)
class Item:
    item_id: str
    set: str  # positive | neg_same | neg_other
    event_id: str
    video_id: str
    start: float
    end: float
    sentence: str
    overlaps_other_uca: bool | None = None

    @property
    def question(self) -> str:
        return f"Does the following happen: {self.sentence.strip().rstrip('.')}?"


def build_items(ev: pl.DataFrame, durations: dict[str, float], seed: int, min_gap: float) -> list[Item]:
    rng = np.random.default_rng(seed)
    rows = list(ev.iter_rows(named=True))
    by_vid: dict[str, list[dict]] = {}
    for e in rows:
        by_vid.setdefault(e["video_id"], []).append(e)
    items = []
    for e in rows:
        a, b, vid = e["start"], e["end"], e["video_id"]
        items.append(Item(f"{e['event_id']}|positive", "positive", e["event_id"], vid, a, b, e["sentence"]))
        L, dur = b - a, durations[vid]
        starts = [x for x in np.arange(0, max(0.0, dur - L) + 1e-9, 0.5)
                  if x + L <= a - min_gap or x >= b + min_gap]
        if starts:
            x = float(starts[int(rng.integers(len(starts)))])
            ov = any(o is not e and min(x + L, o["end"]) > max(x, o["start"]) for o in by_vid[vid])
            items.append(Item(f"{e['event_id']}|neg_same", "neg_same", e["event_id"], vid, x, x + L, e["sentence"], ov))
        pool = [o for o in rows if o["category"] != e["category"]]
        o = pool[int(rng.integers(len(pool)))]
        items.append(Item(f"{e['event_id']}|neg_other", "neg_other", e["event_id"], vid, a, b, o["sentence"]))
    return items


def chunks(start: float, end: float, max_span: float) -> list[tuple[float, float]]:
    n = max(1, math.ceil((end - start) / max_span - 1e-9))
    w = (end - start) / n
    return [(start + i * w, start + (i + 1) * w) for i in range(n)]


@dataclass(frozen=True)
class ZoomSetting:
    vision: str
    name: str
    max_frames: int
    upscale: float
    media_resolution: str | None
    region: str  # whole | crop


def zoom_settings(s: Settings, vision: str) -> list[ZoomSetting]:
    g = getattr(s.tools.eval, f"{vision}_settings")
    out, seen = [], set()
    for mf in g.max_frames:
        for mr in (g.media_resolution or [None]):
            for region in g.region:
                for up in (g.upscale if region == "whole" else [None]):  # a crop ignores the upscale
                    up = up if up is not None else s.tools.zoom.upscale[vision]
                    name = "-".join(x for x in [(mr or "").replace("MEDIA_RESOLUTION_", "").lower() or None,
                                                f"f{mf}", region, f"x{up:g}" if region == "whole" else None] if x)
                    if name not in seen:
                        seen.add(name)
                        out.append(ZoomSetting(vision, name, mf, up, mr, region))
    return out


def text_key(client, prompt, system, user) -> str:
    return hashlib.sha256(json.dumps([client.model_id, client.request_settings(), prompt.sha256, system, user],
                                     sort_keys=True, default=str).encode()).hexdigest()


async def ask_captions(env: Env, client, prompt, user: str) -> dict:
    """Arm A: one text-only answer, cached under paths.zoom_cache/eval_text/<model tag>/."""
    from anveshan.tools.zoom import ZOOM_JSON_SCHEMA, ZoomAnswer, gemini_cost

    key = text_key(client, prompt, prompt.system, user)
    path = env.s.paths.zoom_cache / "eval_text" / client.tag / f"{key}.json"
    if path.exists():
        return {**json.loads(path.read_text()), "cached": True, "cost_usd": 0.0}
    rec = None
    cap = env.s.tools.zoom.max_tokens["gemini" if client.tag == env.s.captioning.gemini.tag else "qwen"]
    for _ in range(2):
        raw = await client.ask_text(prompt.system, user, ZOOM_JSON_SCHEMA, max_tokens=cap)
        try:
            ans = ZoomAnswer.model_validate_json(raw.text or "")
        except ValueError:
            continue
        tin, tout = raw.prompt_tokens or 0, (raw.output_tokens or 0) + (raw.thinking_tokens or 0)
        rec = {"answer": ans.answer, "evidence": ans.evidence, "tokens_in": tin, "tokens_out": tout,
               "cost_usd": gemini_cost(env.s, tin, tout) if client.tag == env.s.captioning.gemini.tag else 0.0}
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(rec, path)
        break
    return {**(rec or {"answer": None, "error": "no valid answer twice"}), "cached": False}


async def g3(env: Env) -> dict:
    from anveshan.caption.clients import make_client
    from anveshan.tools.prompts import load_system_user
    from anveshan.tools.zoom import (
        PEOPLE_LABEL,
        ZoomParams,
        ZoomSpec,
        answer_key_inputs,
        answer_path,
        ask_zoom,
        build_clip,
        people_box,
    )

    s, cfg = env.s, env.s.tools.eval
    ev = dev_events(env)
    vids = sorted(set(ev["video_id"]))
    ctxs = {(vi, v): video_ctx(env, vi, v, None) for vi in s.models.vision for v in vids}
    durations = {v: ctxs[(s.models.vision[0], v)].video(v).duration_s for v in vids}
    items = build_items(ev, durations, cfg.seed, cfg.neg_min_gap_s)
    if env.args.videos:
        chosen = set(env.args.videos.split(","))
        unknown = chosen - set(vids)
        if unknown:
            raise SystemExit(f"--videos not in the dev events: {sorted(unknown)}")
        items = [i for i in items if i.video_id in chosen]
    if env.args.limit:
        keep = set(sorted({i.event_id for i in items})[: env.args.limit])
        items = [i for i in items if i.event_id in keep]
    zprompt = load_system_user("zoom", s.tools.zoom.prompt_version)
    cprompt = load_system_user("zoom_eval_captions", 1)
    servers = {"qwen": reachable(s.captioning.qwen.base_url), "gemini": s.gemini_api_key is not None}
    clients = {m: make_client(m, s) for m in ("gemini", "qwen") if servers[m]}
    out = {"n_items": {k: sum(i.set == k for i in items) for k in ("positive", "neg_same", "neg_other")},
           "neg_same_overlapping_other_uca": sum(bool(i.overlaps_other_uca) for i in items if i.set == "neg_same"),
           "servers": servers, "skipped": [], "answers": [], "zoom_render_chars": []}

    # ---- plan every call (arm A: answerer x caption set; arm B: vision x setting x chunk)
    timelines: dict[tuple[str, str], str] = {}
    from anveshan.tools.registry import call_tool

    for vi in s.models.vision:
        for it in items:
            o = await call_tool(ctxs[(vi, it.video_id)], "get_timeline", {"from_s": it.start, "to_s": it.end})
            timelines[(vi, it.item_id)] = o.text
    a_jobs = []  # (vision of captions, answerer, item, user text)
    for vi in s.models.vision:
        for ans in ("gemini", "qwen"):
            if ans not in clients:
                out["skipped"].append(f"arm A answerer {ans} on {vi} captions: "
                                      f"{'vLLM :8000 unreachable' if ans == 'qwen' else 'no GEMINI_API_KEY'}")
                continue
            for it in items:
                user = cprompt.user.format(start=f"{it.start:.1f}", end=f"{it.end:.1f}",
                                           timeline=timelines[(vi, it.item_id)], question=it.question)
                a_jobs.append((vi, ans, it, user))
    b_jobs = []  # (setting, item, chunk spec)
    wanted = set(env.args.gemini_settings.split(",")) if env.args.gemini_settings else None
    for vi in s.models.vision:
        if vi not in clients:
            out["skipped"].append(f"arm B {vi}: {'vLLM :8000 unreachable' if vi == 'qwen' else 'no GEMINI_API_KEY'}")
            continue
        for zs in zoom_settings(s, vi):
            if vi == "gemini" and wanted is not None and zs.name not in wanted:
                out["skipped"].append(f"arm B gemini {zs.name}: not in --gemini-settings")
                continue
            p = ZoomParams.from_settings(s, vi, max_frames=zs.max_frames, upscale=zs.upscale,
                                         **({"media_resolution": zs.media_resolution} if vi == "gemini" else {}))
            for it in items:
                ctx = ctxs[(vi, it.video_id)]
                for a, b in chunks(it.start, it.end, p.max_span_s):
                    from anveshan.tools.zoom import plan_span

                    a2, b2, _ = plan_span(a, b, durations[it.video_id], p)
                    from anveshan.tools.frames import frames_for

                    box = people_box(ctx, it.video_id, a2, b2) if zs.region == "crop" else None
                    label = PEOPLE_LABEL if box else "whole frame"
                    spec = ZoomSpec(it.video_id, ctx.video_sha(it.video_id), a2, b2,
                                    frames_for(b2 - a2, p.max_frames, p.max_fps), box, label, p)
                    b_jobs.append((zs, it, spec))

    # ---- Gemini cost guard (upper bound: every output at the token cap)
    def cached_b(zs, it, spec):
        ki = answer_key_inputs(clients[zs.vision], zprompt, spec, it.question)
        key = hashlib.sha256(json.dumps(ki, sort_keys=True, default=str).encode()).hexdigest()
        return answer_path(s.paths.zoom_cache, clients[zs.vision].tag, spec.video_id, key).exists()

    def cached_a(ans, user):
        c = clients[ans]
        return (s.paths.zoom_cache / "eval_text" / c.tag / f"{text_key(c, cprompt, cprompt.system, user)}.json").exists()

    g = s.captioning.gemini
    est = {}
    if "gemini" in clients:
        gc = clients["gemini"]
        todo_a = [j for j in a_jobs if j[1] == "gemini" and not cached_a("gemini", j[3])]
        if todo_a:
            tin = await count_tokens(gc, None, cprompt.system + todo_a[0][3], None, None) or 1500
            est["arm A (captions, gemini text)"] = len(todo_a) * (tin * g.price_input_per_mtok +
                                                                    s.tools.zoom.max_tokens["gemini"] * g.price_output_per_mtok) / 1e6
        for zs in [z for z in zoom_settings(s, "gemini") if wanted is None or z.name in wanted]:
            todo = [j for j in b_jobs if j[0] == zs and not cached_b(*j)]
            if not todo:
                continue
            spec = todo[0][2]
            clip, _ = await asyncio.to_thread(build_clip, spec, ctxs[("gemini", spec.video_id)].video_path(spec.video_id),
                                              s.paths.zoom_cache)
            tin = await count_tokens(gc, clip, zprompt.system + zprompt.user, spec.playback_fps, zs.media_resolution)
            per_frame = (tin / spec.n_frames) if tin else 270  # fallback: HIGH-resolution rate, an upper bound
            frames = sum(j[2].n_frames for j in todo)
            est[f"arm B gemini {zs.name}"] = (frames * per_frame + 400 * len(todo)) * g.price_input_per_mtok / 1e6 + \
                len(todo) * s.tools.zoom.max_tokens["gemini"] * g.price_output_per_mtok / 1e6
    total = sum(est.values())
    out["gemini_estimate_usd"] = {k: round(v, 3) for k, v in est.items()} | {"total_upper_bound": round(total, 3)}
    gemini_ok = total <= cfg.gemini_cost_confirm_usd or env.args.yes
    if not gemini_ok:
        cmd = (f"uv run python -m anveshan.eval.tool_eval run --steps g3 --run {env.run.relative_to(ROOT)} --yes"
               + (f" --limit {env.args.limit}" if env.args.limit else "")
               + (f" --videos {env.args.videos}" if env.args.videos else "")
               + (f" --gemini-settings {env.args.gemini_settings}" if env.args.gemini_settings else ""))
        out["refused"] = {"estimate_usd": round(total, 2), "limit_usd": cfg.gemini_cost_confirm_usd, "rerun": cmd}
        out["skipped"].append(f"all Gemini calls: estimate ${total:.2f} > ${cfg.gemini_cost_confirm_usd:.2f} "
                              f"without --yes (rerun: {cmd})")
        log.warning("Gemini estimate $%.2f above $%.2f; rerun with: %s", total, cfg.gemini_cost_confirm_usd, cmd)

    # ---- run: Qwen first, then Gemini (within the guard)
    sem = {"gemini": asyncio.Semaphore(g.concurrency), "qwen": asyncio.Semaphore(s.captioning.qwen.concurrency)}
    spent = {"usd": 0.0}

    async def run_a(vi, ans, it, user):
        async with sem[ans]:
            r = await ask_captions(env, clients[ans], cprompt, user)
        spent["usd"] += r.get("cost_usd", 0.0)
        return {"vision": vi, "arm": "A", "config": f"captions-{ans}", "item_id": it.item_id, "set": it.set,
                "video_id": it.video_id, "answer": r.get("answer"), "evidence": r.get("evidence"),
                "cached": r.get("cached"), "cost_usd": r.get("cost_usd", 0.0)}

    async def run_b(zs, it, spec):
        async with sem[zs.vision]:
            c = await ask_zoom(s, clients[zs.vision], spec, ctxs[(zs.vision, it.video_id)].video_path(it.video_id),
                               it.question, zprompt, s.paths.zoom_cache)
        spent["usd"] += c.cost_usd
        return {"zs": zs, "it": it, "call": c}

    order = [m for m in ("qwen", "gemini") if m in clients and (m != "gemini" or gemini_ok)]
    t0 = time.monotonic()
    rows, b_raw = [], []
    for m in order:
        rows += await asyncio.gather(*[run_a(*j) for j in a_jobs if j[1] == m])
        b_raw += await asyncio.gather(*[run_b(*j) for j in b_jobs if j[0].vision == m])
        log.info("%s calls done (%.0f s, $%.3f so far)", m, time.monotonic() - t0, spent["usd"])
    # merge chunks per (setting, item)
    by: dict[tuple, list] = {}
    for r in b_raw:
        by.setdefault((r["zs"], r["it"]), []).append(r["call"])
    for (zs, it), calls in by.items():
        ans = [c.answer.answer if c.answer else "unclear" for c in calls]
        rows.append({"vision": zs.vision, "arm": "B", "config": zs.name, "item_id": it.item_id, "set": it.set,
                     "video_id": it.video_id, "answer": merge_chunks(ans), "n_calls": len(calls),
                     "evidence": " | ".join(c.answer.evidence for c in calls if c.answer),
                     "clip_path": calls[0].clip_path, "failed_calls": sum(c.answer is None for c in calls),
                     "tokens_in": sum(c.tokens_in or 0 for c in calls), "tokens_out": sum(c.tokens_out or 0 for c in calls),
                     "cost_usd": sum(c.cost_usd for c in calls), "frames": sum(j[2].n_frames for j in b_jobs
                                                                               if j[0] == zs and j[1] == it),
                     "latency_s": sum(c.latency_s for c in calls), "cached": all(c.cached for c in calls)})
        out["zoom_render_chars"] += [len(c.answer.evidence) + 200 for c in calls if c.answer]
    out["spent_usd"] = round(spent["usd"], 4)
    out["items"] = [asdict(it) | {"question": it.question} for it in items]
    out["answers"] = [{k: v for k, v in r.items() if k not in ("zs", "it")} for r in rows]
    out["report"] = g3_report(env, items, rows) if rows else {}
    return out


async def count_tokens(gc, clip, text, fps, media_resolution) -> int | None:
    """Gemini's free count_tokens, or None if it fails."""
    T = gc.T
    parts = ([T.Part(inline_data=T.Blob(data=clip.read_bytes(), mime_type="video/mp4"),
                     video_metadata=T.VideoMetadata(fps=fps))] if clip else []) + [T.Part(text=text)]
    cfg = None
    if media_resolution:
        cfg = T.CountTokensConfig(generation_config=T.GenerationConfig(media_resolution=media_resolution))
    for c in ([cfg, None] if cfg is not None else [None]):
        # The Developer API rejects a generation_config here; then the count is at the default resolution
        # (the Stage 5a smoke run measured LOW and MEDIUM alike at ~70 tokens per frame for video).
        try:
            r = await gc.client.aio.models.count_tokens(model=gc.model_id,
                                                        contents=[T.Content(role="user", parts=parts)], config=c)
            return r.total_tokens
        except Exception as e:  # noqa: BLE001 - only an estimate
            log.info("count_tokens %s failed (%s)", "with media resolution" if c else "", str(e)[:120])
    log.warning("count_tokens failed; using the fallback rate")
    return None


def g3_report(env: Env, items: list[Item], rows: list[dict]) -> dict:
    cfg = env.s.tools.eval
    df = pl.DataFrame(rows, infer_schema_length=None)
    rep = {}
    yes = lambda xs: [float(x == "yes") for x in xs]
    for vi in df["vision"].unique().sort().to_list():
        d = df.filter(pl.col("vision") == vi)
        configs = d.select("arm", "config").unique().sort("arm", "config").rows()
        get = {c: {r["item_id"]: r for r in d.filter(pl.col("config") == c).iter_rows(named=True)} for _, c in configs}
        conf_rows = []
        for arm, c in configs:
            r = {"arm": arm, "config": c}
            for st in ("positive", "neg_same", "neg_same_clean", "neg_other"):
                its = [i for i in items if (i.set == st or (st == "neg_same_clean" and i.set == "neg_same"
                                                             and not i.overlaps_other_uca))
                       and i.item_id in get[c] and get[c][i.item_id]["answer"]]
                ans = [get[c][i.item_id]["answer"] for i in its]
                m, lo, hi = cluster_ci(yes(ans), [i.video_id for i in its], cfg.n_boot, cfg.seed)
                r[st] = {"n": len(its), "yes": m, "ci": [lo, hi],
                         "unclear": float(np.mean([a == "unclear" for a in ans])) if ans else float("nan")}
            if arm == "B":
                rr = list(get[c].values())
                r["per_call"] = {"tokens_in": float(np.mean([x["tokens_in"] / x["n_calls"] for x in rr])),
                                 "tokens_out": float(np.mean([x["tokens_out"] / x["n_calls"] for x in rr])),
                                 "usd": float(np.mean([x["cost_usd"] / x["n_calls"] for x in rr])),
                                 "frames": float(np.mean([x["frames"] / x["n_calls"] for x in rr])),
                                 "latency_s": float(np.mean([x["latency_s"] / x["n_calls"] for x in rr if not x["cached"]]
                                                            or [float("nan")]))}
            conf_rows.append(r)
        combos = []
        for _, ca in [x for x in configs if x[0] == "A"]:
            for _, cb in [x for x in configs if x[0] == "B"]:
                pos = [i for i in items if i.set == "positive" and i.item_id in get[ca] and i.item_id in get[cb]
                       and get[ca][i.item_id]["answer"]]
                neg = [i for i in items if i.set != "positive" and i.item_id in get[ca] and i.item_id in get[cb]
                       and get[ca][i.item_id]["answer"]]
                def A(its, ga=get[ca]):
                    return [ga[i.item_id]["answer"] for i in its]

                def B(its, gb=get[cb]):
                    return [gb[i.item_id]["answer"] for i in its]

                k1, n1 = rescue_rate(A(pos), B(pos))
                k2, n2 = false_yes_added(A(neg), B(neg))
                resc = [float(b == "yes") for a, b in zip(A(pos), B(pos), strict=True) if a != "yes"]
                fya = [float(b == "yes") for a, b in zip(A(neg), B(neg), strict=True) if a == "no"]
                cr = {"A": ca, "B": cb,
                      "rescue": {"k": k1, "n": n1, "ci": cluster_ci(resc, [i.video_id for i, a in zip(pos, A(pos), strict=True)
                                                                         if a != "yes"], cfg.n_boot, cfg.seed)},
                      "false_yes_added": {"k": k2, "n": n2, "ci": cluster_ci(fya, [i.video_id for i, a in
                                                                                 zip(neg, A(neg), strict=True) if a == "no"],
                                                                             cfg.n_boot, cfg.seed)},
                      "B_minus_A_yes_pos": paired_diff_ci(yes(A(pos)), yes(B(pos)), [i.video_id for i in pos], cfg.n_boot,
                                                          cfg.seed),
                      "B_minus_A_yes_neg": paired_diff_ci(yes(A(neg)), yes(B(neg)), [i.video_id for i in neg], cfg.n_boot,
                                                          cfg.seed),
                      "rules": {}}
                for rule in ("zoom-first", "and", "or"):
                    cr["rules"][rule] = {
                        "pos_yes": float(np.mean([combine(a, b, rule) == "yes" for a, b in zip(A(pos), B(pos), strict=True)]))
                        if pos else float("nan"),
                        "neg_yes": float(np.mean([combine(a, b, rule) == "yes" for a, b in zip(A(neg), B(neg), strict=True)]))
                        if neg else float("nan")}
                by_item = {i.item_id: i for i in items}
                cr["examples_rescued"] = [{"item": i.item_id, "question": i.question, "A": get[ca][i.item_id].get("evidence"),
                                           "B": get[cb][i.item_id]["evidence"], "clip": get[cb][i.item_id]["clip_path"]}
                                          for i in pos if get[ca][i.item_id]["answer"] != "yes"
                                          and get[cb][i.item_id]["answer"] == "yes"][:5]
                cr["examples_false_yes"] = [{"item": i.item_id, "set": by_item[i.item_id].set, "question": i.question,
                                             "B": get[cb][i.item_id]["evidence"], "clip": get[cb][i.item_id]["clip_path"]}
                                            for i in neg if get[ca][i.item_id]["answer"] == "no"
                                            and get[cb][i.item_id]["answer"] == "yes"][:5]
                combos.append(cr)
        b_rows = [r for r in conf_rows if r["arm"] == "B" and r["positive"]["n"]]
        best = max(b_rows, key=lambda r: (r["positive"]["yes"] - (r["neg_same"]["yes"] + r["neg_other"]["yes"]) / 2,
                                          -r["per_call"]["tokens_in"]), default=None)
        rep[vi] = {"configs": conf_rows, "combined": combos, "best_setting": best["config"] if best else None}
    return rep


# ---------------------------------------------------------------- summary


def summary_md(run: Path) -> str:
    res = {p.stem: json.loads(p.read_text()) for p in sorted((run / "results").glob("*.json"))}
    head = f"# Stage 5a: tool evaluation on dev\n\nRun `{run.relative_to(ROOT)}`. Steps present: "
    L = [head + f"{', '.join(sorted(res)) or 'none'}.\n"]
    if "g1" in res:
        r = res["g1"]
        L.append("## G1 — search_events regression\n")
        L.append(f"Reranker: {r['reranker']}; k = {r['k']}.\n")
        L.append("| vision (captions) | queries | = index.search | = Stage 4 top-k |\n|---|---|---|---|")
        for v, x in r["visions"].items():
            if "skipped" in x:
                L.append(f"| {v} | skipped: {x['skipped']} | | |")
            else:
                L.append(f"| {v} (`{x['caption_tag']}`) | {x['queries']} | {x['equal_to_index_search']} | "
                         f"{x['equal_to_stage4_top_k']} / {x['stage4_compared']} |")
        L.append("")
    if "g2" in res:
        r = res["g2"]
        L.append("## G2 — does the reranker score mean anything?\n")
        L.append(f"Rule: {r['rule_applied']}.\n")
        L.append("| captions | positives | median top-1 score (pos) | AUROC rerank | AUROC cosine | threshold @ "
                 f"{pct(r['precision_target'], 0)} precision | context: AUROC correct vs wrong top-1 (no server) |")
        L.append("|---|---|---|---|---|---|---|")
        for m, x in r["tags"].items():
            med = float(np.median(x["pos_rerank"])) if x["pos_rerank"] else float("nan")
            th = x.get("threshold")
            ar = "skipped" if "skipped" in x else f"{x['auroc_rerank']:.3f}"
            ac = "—" if "skipped" in x else f"{x['auroc_cosine']:.3f}"
            L.append(f"| {m} | {x['n_positive']} | {med:.2f} | {ar} | {ac} | "
                     f"{(f'{th['threshold']:.2f} (recall {pct(th['recall'])})' if th else '—')} | "
                     f"{x['context_auroc_correct_vs_wrong_top1']:.3f} |")
        for m, x in r["tags"].items():
            if "skipped" in x:
                L.append(f"\n{m}: {x['skipped']}")
        L.append("")
    if "g4" in res:
        r = res["g4"]
        f = r["fragmentation"]
        L.append("## G4 — tracks\n")
        L.append("| person tracks | count | median | p90 | share < 4 s |\n|---|---|---|---|---|")
        for k in ("raw", "joined"):
            L.append(f"| {k} | {f[k]['count']} | {f[k]['median_s']:.1f} s | {f[k]['p90_s']:.1f} s | "
                     f"{pct(f[k]['share_under_4s'])} |")
        L.append(f"\nBoundaries ({r['n_boundaries']} UCA start/end times; a track boundary counts within "
                 f"±{r['boundary_window_s']:g} s). 'chance' = the same with each GT time shifted at random by up to "
                 "±30 s: what boundary density alone gives. Rough: a GT boundary need not be a person's entry or exit.\n")
        L.append("| tracks | times | has a track boundary | median dist. track | median dist. window edge | track closer |")
        L.append("|---|---|---|---|---|---|")
        for k, x in r["boundaries"].items():
            for lab, y in x.items():
                L.append(f"| {k} | {lab} | {pct(y['share_with_track_boundary'])} | {y['median_track_dist_s']:.2f} s | "
                         f"{y['median_window_dist_s']:.2f} s | {pct(y['share_track_closer'])} |")
        L.append("")
    if "g5" in res:
        r = res["g5"]
        L.append("## G5 — output size and speed (tokens ≈ chars / 4, an estimate)\n")
        L.append("| tool | calls | tokens p50 | tokens p90 | latency p50 | latency p99 |\n|---|---|---|---|---|---|")
        for t_, x in r["per_tool"].items():
            lat = lambda v: "—" if v is None else f"{1000 * v:.0f} ms"
            L.append(f"| {t_} | {x['n']} | {x.get('tokens_p50_est', float('nan')):.0f} | {x['tokens_p90_est']:.0f}"
                     f"{' (template)' if x.get('estimated_from_template') else ''} | {lat(x.get('latency_p50_s'))} | "
                     f"{lat(x.get('latency_p99_s'))} |")
        c = r["context_estimate"]
        L.append(f"\nPlanner context estimate: {c['system']} system + {c['schemas_est']:.0f} schemas + {c['steps']} × "
                 f"({c['worst_p90_output_est']:.0f} worst p90 output + {c['call_tokens']} call) = **{c['total_est']:.0f}** "
                 f"tokens, {'under' if c['fits'] else 'OVER'} the {c['limit']} limit.\n")
    if "g3" in res:
        r = res["g3"]
        L.append("## G3 — zoom: accurate, and better than captions?\n")
        n = r["n_items"]
        L.append("Each item is a (UCA sentence, time span) pair asked as a yes/no question: **positive** = the "
                 "sentence's own span; **neg (same video)** = the same sentence over a span of equal length elsewhere "
                 "in the video (at least 2 s from the event); **neg (other sentence)** = the event's own span with a "
                 "sentence from a video of another category. Arm A answers from the captions "
                 "(timeline text), arm B from zoom_in on the footage.\n")
        L.append(f"Items: {n['positive']} positive, {n['neg_same']} same-video negatives "
                 f"({r['neg_same_overlapping_other_uca']} of them overlap another UCA sentence's span), "
                 f"{n['neg_other']} other-sentence negatives. Spent **${r.get('spent_usd', 0):.3f}**.\n")
        est = r.get("gemini_estimate_usd", {})
        if est:
            L.append("| Gemini cost estimate (upper bound: every answer at the token cap) | USD |\n|---|---|")
            L += [f"| {k} | {v:.2f} |" for k, v in est.items() if k != "total_upper_bound"]
            L.append(f"| **total** | **{est.get('total_upper_bound', 0):.2f}** |\n")
        for x in r["skipped"]:
            L.append(f"- skipped: {x}")
        for vi, x in r.get("report", {}).items():
            L.append(f"\n### {vi}\n")
            L.append("| arm | config | yes on positives | yes on neg (same video) | … not overlapping another UCA span | "
                     "yes on neg (other sentence) | unclear (pos) | tokens in / call | $ / call |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for c in x["configs"]:
                pc = c.get("per_call", {})
                clean = (f"{ci_txt(c['neg_same_clean']['yes'], *c['neg_same_clean']['ci'])} "
                         f"(n={c['neg_same_clean']['n']})" if "neg_same_clean" in c else "—")
                L.append(f"| {c['arm']} | {c['config']} | {ci_txt(c['positive']['yes'], *c['positive']['ci'])} | "
                         f"{ci_txt(c['neg_same']['yes'], *c['neg_same']['ci'])} | {clean} | "
                         f"{ci_txt(c['neg_other']['yes'], *c['neg_other']['ci'])} | {pct(c['positive']['unclear'])} | "
                         f"{pc.get('tokens_in', float('nan')):.0f} | {pc.get('usd', 0):.4f} |")
            L.append("\n| captions (A) | zoom (B) | rescue rate | false yes added | B−A yes (pos) | B−A yes (neg) | "
                     "zoom-first pos/neg | and pos/neg | or pos/neg |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for c in x["combined"]:
                rr = c["rules"]
                L.append(f"| {c['A']} | {c['B']} | {c['rescue']['k']}/{c['rescue']['n']} {ci_txt(*c['rescue']['ci'])} | "
                         f"{c['false_yes_added']['k']}/{c['false_yes_added']['n']} {ci_txt(*c['false_yes_added']['ci'])} | "
                         f"{ci_txt(*c['B_minus_A_yes_pos'])} | {ci_txt(*c['B_minus_A_yes_neg'])} | "
                         + " | ".join(f"{pct(rr[k]['pos_yes'])} / {pct(rr[k]['neg_yes'])}" for k in ("zoom-first", "and", "or"))
                         + " |")
            L.append(f"\nBest zoom setting (yes on positives − mean yes on negatives): **{x['best_setting']}**.")
    return "\n".join(L) + "\n"


def g3_answers_md(r: dict) -> str:
    """Every G3 question with every arm's answer and evidence, grouped by UCA event: for reading by hand."""
    ans: dict[str, list[dict]] = {}
    for a in r["answers"]:
        ans.setdefault(a["item_id"], []).append(a)
    sets = {"positive": "POSITIVE (should be yes)", "neg_same": "NEG same video (should be no)",
            "neg_other": "NEG other sentence (should be no)"}
    L = ["# G3 answers by question\n", ("✓ = the answer is right for this item (yes on a positive, no on a negative); "
         "? = unclear. Arm B evidence joins the chunks of a long span with ' | '.\n")]
    by_event: dict[str, list[dict]] = {}
    for it in r["items"]:
        by_event.setdefault(it["event_id"], []).append(it)
    for eid, its in by_event.items():
        L.append(f"## {eid}\n")
        for it in its:
            want = "yes" if it["set"] == "positive" else "no"
            ov = " — overlaps another UCA span" if it.get("overlaps_other_uca") else ""
            L.append(f"### {sets[it['set']]}: {it['start']:.1f}–{it['end']:.1f} s{ov}\n")
            L.append(f"> {it['question']}\n")
            L.append("| arm | config | answer | evidence | clip |\n|---|---|---|---|---|")
            for a in sorted(ans.get(it["item_id"], []), key=lambda a: (a["vision"], a["arm"], a["config"])):
                mark = "✓" if a["answer"] == want else ("?" if a["answer"] == "unclear" else "✗")
                ev = (a.get("evidence") or "").replace("|", "/").replace("\n", " ")
                clip = f"`{a['clip_path']}`" if a.get("clip_path") else ""
                L.append(f"| {a['vision']} {a['arm']} | {a['config']} | {mark} {a['answer']} | {ev} | {clip} |")
            L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main


async def run_steps(env: Env, steps: list[str]) -> None:
    fns = {"g1": g1, "g2": g2, "g4": g4, "g5": g5, "g3": g3}
    for st in steps:
        t0 = time.monotonic()
        log.info("step %s", st)
        fn = fns[st]
        res = await fn(env) if asyncio.iscoroutinefunction(fn) else fn(env)
        res["seconds"] = round(time.monotonic() - t0, 1)
        env.result(st, res)
        (env.run / "summary.md").write_text(summary_md(env.run))
        if st == "g3" and res.get("items"):
            (env.run / "g3_answers.md").write_text(g3_answers_md(res))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.tool_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--steps", default=",".join(STEPS))
    r.add_argument("--run", type=Path, help="add to an existing run folder")
    r.add_argument("--yes", action="store_true", help="allow Gemini calls above tools.eval.gemini_cost_confirm_usd")
    r.add_argument("--limit", type=int, default=0, help="G3: only the first N UCA events (smoke test)")
    r.add_argument("--videos", default="", help="G3: only these dev videos (comma-separated video ids)")
    r.add_argument("--gemini-settings", default="", help="G3: only these Gemini zoom settings (comma-separated names)")
    args = ap.parse_args(argv)
    s = load_settings()
    steps = [x.strip() for x in args.steps.split(",") if x.strip()]
    if bad := set(steps) - set(STEPS):
        raise SystemExit(f"unknown steps {sorted(bad)}; choose from {STEPS}")
    from anveshan.index import db
    from anveshan.index.embed import CachedEmbedder, make_embedder

    if args.run:
        run = args.run if args.run.is_absolute() else ROOT / args.run
    else:
        run = new_run_dir(s.paths.runs, run_folder("tools", "eval", s.tools.eval.split))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(run / "tool_eval.log")])
    conn = db.connect(s)
    env = Env(s, run, conn, CachedEmbedder(make_embedder(s), conn), args)
    man = run / "manifest.json"
    prev = json.loads(man.read_text()) if man.exists() else {"invocations": []}
    prev["invocations"].append({"argv": sys.argv[1:], "git": git_info(), "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "config_sha256": hashlib.sha256((ROOT / "configs" / "default.yaml").read_bytes()).hexdigest(),
                                "database": db.versions(conn), "tools": s.tools.model_dump(mode="json"),
                                "servers": {"vllm_8000": reachable(s.captioning.qwen.base_url),
                                            "reranker": reachable(s.index.rerank.models[s.index.rerank.model].base_url)}})
    write_json_atomic(prev, man)
    asyncio.run(run_steps(env, steps))
    print(f"run: {run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
