"""Stage 4 Part E: how well the event index finds the caption that describes each dev UCA sentence.

    uv run python -m anveshan.eval.retrieval labels           # label check: ungated + gated labels, judge calls needed
    uv run python -m anveshan.eval.retrieval judge [--yes]    # judge the gated inputs not yet in the judge cache
    uv run python -m anveshan.eval.retrieval reproduce        # step 1: ungated, strict, no collapse, flat, bge-large
    uv run python -m anveshan.eval.retrieval eval             # steps 2-7 -> runs/index/eval/<split>/<ts_git>/summary.md

Queries are the 239 dev UCA sentences (Stage 3b loader). For each sentence the judge marked as described,
`matched_event` numbers one caption in the judge's input (format_captions: events numbered 1..N over the
windows overlapping the event by >= min(1 s, duration), failed windows add no numbers). `caption_keys`
replays that numbering to turn it into an event_key, checked against n_caption_events on every item.

Correct result:
- strict: the returned event is the matched caption.
- group (headline): the returned event is in the matched caption's group (same window set and model)
  and its own window overlaps the true event by the same rule.
- time: the returned event's window overlaps the true event (any caption).

Labels: ungated from the Stage 3b judge run (x2-v2 + Gemini). Gated from judging only the kept windows'
captions (gate_impact.build_gated_items), read from the judge cache; a gated input never judged is a
judge call, made only by `judge` (with a cost estimate first).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import dataclass

import numpy as np
import polars as pl

from anveshan.config import Settings, load_settings
from anveshan.eval.caption_metrics import (
    load_captions,
    load_events,
    model_tags,
    run_judge,
)
from anveshan.eval.gate_impact import build_gated_items, judge_keys
from anveshan.eval.judge import make_judge
from anveshan.eval.judge_select import EPS, overlap_threshold, overlapping_windows
from anveshan.index import db
from anveshan.index import search as S
from anveshan.index.build import caption_grid, event_key, kept_windows
from anveshan.index.embed import CachedEmbedder, make_embedder
from anveshan.ingest.runlog import git_info, run_folder, start_run, write_json_atomic

log = logging.getLogger("anveshan.eval.retrieval")
MODELS = ("gemini", "qwen")


# ---------------------------------------------------------------- labels


@dataclass(frozen=True)
class Label:
    event_id: str
    video_id: str
    start: float
    end: float
    sentence: str
    status: str  # judge | no_captions | no_window | gated_out
    described: bool
    matched_key: str | None  # event_key of the matched caption (described only)


def caption_keys(windows: list[dict], start: float, end: float, min_overlap_s: float, tag: str, grid: str,
                 video_id: str) -> list[str]:
    """event_keys in format_captions' numbering: key[n - 1] is caption number n."""
    keys = []
    for w in overlapping_windows(windows, start, end, min_overlap_s):
        if w["status"] != "ok":
            continue
        keys += [event_key(tag, grid, video_id, w["window_idx"], i) for i in range(len(w["events"]))]
    return keys


def to_label(ev: dict, status: str, described: bool | None, matched: int | None, n_caption_events: int,
             windows: list[dict], min_overlap_s: float, tag: str, grid: str) -> Label:
    keys = caption_keys(windows, ev["start"], ev["end"], min_overlap_s, tag, grid, ev["video_id"])
    if status in ("judge", "no_captions") and len(keys) != n_caption_events:
        raise ValueError(f"{ev['event_id']} ({tag}): replayed {len(keys)} captions, judge saw {n_caption_events}")
    d = bool(described) and status == "judge"
    if d and not 1 <= matched <= len(keys):
        raise ValueError(f"{ev['event_id']} ({tag}): matched_event {matched} outside 1..{len(keys)}")
    return Label(ev["event_id"], ev["video_id"], ev["start"], ev["end"], ev["sentence"], status, d,
                 keys[matched - 1] if d else None)


def ungated_labels(s: Settings, events: pl.DataFrame, caps: dict) -> dict[str, dict[str, Label]]:
    res = pl.read_parquet(s.eval.retrieval.ungated_judge_run / "judge_results.parquet")
    by = {(r["event_id"], r["model"]): r for r in res.iter_rows(named=True)}
    tags, grid, mo = model_tags(s), caption_grid(s), s.eval.caption_metrics.min_overlap_s
    out: dict[str, dict[str, Label]] = {m: {} for m in MODELS}
    for ev in events.iter_rows(named=True):
        for m in MODELS:
            r = by[(ev["event_id"], m)]
            out[m][ev["event_id"]] = to_label(ev, r["status"], r["described"], r["matched_event"],
                                              r["n_caption_events"], caps[m].get(ev["video_id"], []), mo,
                                              tags[m], grid)
    return out


def gated_items(s: Settings, events: pl.DataFrame, caps: dict) -> list[dict]:
    """3c's gated judge items for the configured gate (must be eval.retrieval.gate_id)."""
    from anveshan.index.build import gate_name

    gid = s.eval.retrieval.gate_id
    if gate_name(s, s.gate) != gid:
        raise SystemExit(f"the `gate:` block is {gate_name(s, s.gate)}, eval.retrieval.gate_id is {gid}")
    vids = sorted({v for m in caps for v in caps[m]})
    kept = kept_windows(s, vids, caption_grid(s))
    return build_gated_items(events, caps, {gid: kept}, s.eval.caption_metrics.min_overlap_s)


def cached_outputs(s: Settings, items: list[dict]) -> tuple[dict[str, dict | None], dict[str, str], set[str]]:
    """{item_id: judge output dict, or None if not cached} for `judge` items; also the keys and cached set."""
    judge = make_judge(s)
    keys, cached = judge_keys(s, items)
    out = {}
    for it in items:
        if it["status"] != "judge":
            continue
        rec = judge.cache.get(judge.judge_id, keys[it["item_id"]]) if keys[it["item_id"]] in cached else None
        out[it["item_id"]] = (rec or {}).get("output")
    return out, keys, cached


def gated_labels(s: Settings, events: pl.DataFrame, caps: dict, items: list[dict]) -> tuple[dict, dict]:
    """Gated labels per model from the judge cache, and per-model counts of judge items not cached."""
    outputs, _, _ = cached_outputs(s, items)
    tags, grid, mo = model_tags(s), caption_grid(s), s.eval.caption_metrics.min_overlap_s
    ev_by = {e["event_id"]: e for e in events.iter_rows(named=True)}
    out: dict[str, dict[str, Label]] = {m: {} for m in MODELS}
    missing = {m: 0 for m in MODELS}
    for it in items:
        m, ev = it["model"], ev_by[it["event_id"]]
        o = outputs.get(it["item_id"]) if it["status"] == "judge" else None
        if it["status"] == "judge" and o is None:
            missing[m] += 1
            continue
        kept_idx = set(it["window_idx"]) if it["status"] in ("judge", "no_captions") else set()
        wins = [w for w in caps[m].get(ev["video_id"], []) if w["window_idx"] in kept_idx]
        out[m][it["event_id"]] = to_label(ev, it["status"], o and o["described"], o and o["matched_event"],
                                          it["n_caption_events"], wins, mo, tags[m], grid)
    return out, missing


# ---------------------------------------------------------------- search outcomes and metrics


def overlaps(w_start: float, w_end: float, start: float, end: float, min_overlap_s: float) -> bool:
    return min(w_end, end) - max(w_start, start) >= overlap_threshold(end - start, min_overlap_s) - EPS


@dataclass(frozen=True)
class Outcome:
    event_id: str
    video_id: str
    described: bool
    rank_strict: int | None  # 1-based rank of the first correct result, None if not in the list
    rank_group: int | None
    rank_time: int | None
    hits: tuple  # the ranked Hit list


def outcome(label: Label, hits: list, groups: dict[str, str], min_overlap_s: float) -> Outcome:
    def first(pred):
        return next((r for r, h in enumerate(hits, 1) if pred(h)), None)

    mg = groups.get(label.matched_key) if label.matched_key else None
    ov = lambda h: overlaps(h.start_s, h.end_s, label.start, label.end, min_overlap_s)
    return Outcome(label.event_id, label.video_id, label.described,
                   first(lambda h: h.event_key == label.matched_key) if label.described else None,
                   first(lambda h: groups.get(h.event_key) == mg and ov(h)) if label.described else None,
                   first(ov), tuple(hits))


def recall(ranks: list[int | None], k: int) -> float:
    return float(np.mean([r is not None and r <= k for r in ranks])) if ranks else float("nan")


def mrr(ranks: list[int | None], k: int) -> float:
    return float(np.mean([1.0 / r if r is not None and r <= k else 0.0 for r in ranks])) if ranks else float("nan")


def scores(outs: list[Outcome], ks: list[int], mrr_k: int, crit: str = "group") -> dict:
    """The four scores of Part E for one setting. crit: strict | group (headline)."""
    rank = lambda o: getattr(o, f"rank_{crit}")
    desc = [o for o in outs if o.described]
    row = {"n_events": len(outs), "n_described": len(desc), "caption_recall": len(desc) / len(outs)}
    for k in ks:
        row[f"search_r@{k}"] = recall([rank(o) for o in desc], k)
        row[f"e2e_r@{k}"] = recall([rank(o) if o.described else None for o in outs], k)
        row[f"time_r@{k}"] = recall([o.rank_time for o in outs], k)
    row[f"search_mrr@{mrr_k}"] = mrr([rank(o) for o in desc], mrr_k)
    row[f"e2e_mrr@{mrr_k}"] = mrr([rank(o) if o.described else None for o in outs], mrr_k)
    return row


def load_groups(conn, model_id: str, window_set: str, tag: str) -> dict[str, str]:
    return dict(conn.execute("SELECT g.event_key, g.group_id FROM event_groups g JOIN events e USING (event_key) "
                             "WHERE g.model_id = %s AND g.window_set = %s AND e.caption_tag = %s",
                             (model_id, window_set, tag)).fetchall())


def run_setting(conn, s: Settings, emb, labels: dict[str, Label], tag: str, *, scope: str, window_set: str,
                collapse: bool, method: str = "flat", k: int = 10, reranker=None) -> list[Outcome]:
    """Every event's query through the real search functions; scope: video (its own video) | all.
    method: flat | ivf | hnsw (vector search) | keyword | hybrid."""
    groups = load_groups(conn, emb.model_id, window_set, tag)
    mo = s.eval.caption_metrics.min_overlap_s
    out = []
    for lab in labels.values():
        qv = emb.query_vector(lab.sentence)
        f = {"video_id": lab.video_id if scope == "video" else None, "window_set": window_set}
        if method == "keyword":
            hits = S.search_keyword(conn, s, lab.sentence, caption_tag=tag, k=k, collapse=collapse,
                                    model_id=emb.model_id, **f)
        elif method == "hybrid":
            hits = S.search_hybrid(conn, s, lab.sentence, qv, caption_tag=tag, k=k, collapse=collapse, **f)
        else:
            hits = S.search(conn, s, qv, caption_tag=tag, k=k, collapse=collapse, method=method,
                            reranker=reranker, query_text=lab.sentence, **f)
        out.append(outcome(lab, hits, groups, mo))
    return out


# ---------------------------------------------------------------- commands


def label_summary(lab: dict[str, Label]) -> dict:
    st: dict[str, int] = {}
    for x in lab.values():
        st[x.status] = st.get(x.status, 0) + 1
    return {"events": len(lab), "described": sum(x.described for x in lab.values()), "status": st}


def cmd_labels(s: Settings, args) -> int:
    run = start_run(s.paths.runs, run_folder("index", "eval", s.eval.retrieval.split, "labels"), "retrieval")
    events, _ = load_events(s)
    caps = load_captions(s)
    ung = ungated_labels(s, events, caps)
    items = gated_items(s, events, caps)
    gat, missing = gated_labels(s, events, caps, items)
    _, keys, cached = cached_outputs(s, items)
    todo = {m: len({keys[it["item_id"]] for it in items if it["model"] == m and it["status"] == "judge"
                    and keys[it["item_id"]] not in cached}) for m in MODELS}
    # Gemini gated labels from the cache must equal 3c's gated run (its qwen rows are v1 captions: unused)
    ref = pl.read_parquet(s.eval.retrieval.gated_judge_run / "judge_results.parquet").filter(
        (pl.col("gate") == s.eval.retrieval.gate_id) & (pl.col("model") == "gemini"))
    ref_d = {r["event_id"]: (r["status"], bool(r["described"]), r["matched_event"]) for r in ref.iter_rows(named=True)}
    mism = [e for e, x in gat["gemini"].items()
            if (x.status, x.described) != ref_d[e][:2] or (x.described and x.matched_key is None)]
    rep = {"ungated": {m: label_summary(ung[m]) for m in MODELS},
           "gated": {m: label_summary(gat[m]) for m in MODELS},
           "gated_items_not_cached": missing, "distinct_judge_calls_needed": todo,
           "estimated_cost_usd": round(sum(todo.values()) * s.eval.caption_metrics.judge_per_call_usd, 2),
           "gemini_gated_vs_3c_run": {"events": len(ref_d), "mismatches": mism}}
    write_json_atomic(rep, run / "labels.json")
    print(json.dumps(rep, indent=1))
    return 0


def cmd_judge(s: Settings, args) -> int:
    events, _ = load_events(s)
    caps = load_captions(s)
    items = gated_items(s, events, caps)
    _, keys, cached = cached_outputs(s, items)
    first: dict[str, dict] = {}
    for it in items:
        if it["status"] == "judge" and keys[it["item_id"]] not in cached:
            first.setdefault(keys[it["item_id"]], it)
    est = len(first) * s.eval.caption_metrics.judge_per_call_usd
    print(f"{len(first)} distinct gated judge inputs not cached; estimate ${est:.2f}")
    if not first:
        return 0
    if not args.yes:
        raise SystemExit("rerun with --yes to make these judge calls")
    run = start_run(s.paths.runs, run_folder("index", "eval", s.eval.retrieval.split, "judge"), "retrieval")
    rows, summ = run_judge(s, list(first.values()))
    pl.DataFrame(rows).drop("reason").write_csv(run / "judge_calls.csv")
    write_json_atomic({"git": git_info(), "summary": summ}, run / "manifest.json")
    print(json.dumps(summ, indent=1))
    return 1 if summ["judge_failures"] else 0


def fmt(x: float) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def cmd_reproduce(s: Settings, args) -> int:
    """Step 1: ungated (all windows), strict, no collapse, default model, flat."""
    run = start_run(s.paths.runs, run_folder("index", "eval", s.eval.retrieval.split, "reproduce"), "retrieval")
    events, _ = load_events(s)
    caps = load_captions(s)
    ung = ungated_labels(s, events, caps)
    conn = db.connect(s)
    emb = CachedEmbedder(make_embedder(s), conn)
    tags = model_tags(s)
    rows, outs = [], {}
    for m in MODELS:
        for scope in ("video", "all"):
            o = run_setting(conn, s, emb, ung[m], tags[m], scope=scope, window_set="all", collapse=False)
            outs[(m, scope)] = o
            for crit in ("strict", "group"):
                rows.append({"model": m, "scope": scope, "criterion": crit,
                             **scores(o, s.eval.retrieval.ks, s.eval.retrieval.mrr_k, crit)})
    df = pl.DataFrame(rows)
    df.write_csv(run / "reproduce.csv")
    target = {("gemini", "video"): 0.686, ("qwen", "video"): 0.586, ("gemini", "all"): 0.424, ("qwen", "all"): 0.312}
    lines = []
    for r in df.filter(pl.col("criterion") == "strict").iter_rows(named=True):
        t = target[(r["model"], r["scope"])]
        lines.append(f"{r['model']:6s} {r['scope']:5s} search r@5 strict {fmt(r['search_r@5'])} "
                     f"(target {t}, diff {r['search_r@5'] - t:+.3f}) r@1 {fmt(r['search_r@1'])} "
                     f"r@10 {fmt(r['search_r@10'])} described {r['n_described']}")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        log.info("\n%s\n%s", "\n".join(lines), df)
    write_json_atomic({"git": git_info(), "embedding_model": emb.model_id, "embed_cache": {"hits": emb.hits,
                       "misses": emb.misses}}, run / "manifest.json")
    print(f"run: {run}")
    return 0


# ---------------------------------------------------------------- step 2+: pool, random baseline, joined text


@dataclass
class Pool:
    """Every event of one caption set in memory (for the random baseline, repeats and joined text)."""

    keys: list[str]
    video: np.ndarray
    start: np.ndarray
    end: np.ndarray
    window: np.ndarray
    kept: np.ndarray
    text: list[str]
    groups: dict[str, dict[str, str]]  # window set -> {event_key: group_id}
    vectors: np.ndarray  # rows = keys, default embedding model

    def mask(self, scope_video: str | None, window_set: str) -> np.ndarray:
        m = np.ones(len(self.keys), dtype=bool) if window_set == "all" else self.kept.copy()
        if scope_video is not None:
            m &= self.video == scope_video
        return m


def load_pool(conn, s: Settings, tag: str, model_id: str) -> Pool:
    from anveshan.index.embed import as_array

    rows = conn.execute("SELECT e.event_key, e.video_id, e.start_s, e.end_s, e.window_idx, e.gate_kept, e.text, "
                        "x.embedding FROM events e JOIN event_embeddings x USING (event_key) WHERE e.caption_tag = %s "
                        "AND e.grid = %s AND x.model_id = %s ORDER BY e.event_key", (tag, caption_grid(s), model_id))
    rows = rows.fetchall()
    return Pool([r[0] for r in rows], np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
                np.array([r[3] for r in rows]), np.array([r[4] for r in rows]), np.array([r[5] for r in rows]),
                [r[6] for r in rows], {ws: load_groups(conn, model_id, ws, tag) for ws in ("gated", "all")},
                np.stack([as_array(r[7]) for r in rows]))


def random_baseline(pool: Pool, labels: dict[str, Label], *, scope: str, window_set: str, collapse: bool,
                    ks: list[int], mrr_k: int, shuffles: int, seed: int, min_overlap_s: float) -> dict:
    """Expected scores of a random ranking of the same candidates, with the same collapse and hit rules.

    A random ranking of events followed by collapse ranks each group by the earliest of its members, and
    shows a uniformly random member: so a group's key is the minimum of n uniforms (1 - U^(1/n)) and it
    counts as correct with probability (members that would count) / n. Monte Carlo over `shuffles`."""
    rng = np.random.default_rng(seed)
    K = max(max(ks), mrr_k)
    ranks: dict[str, dict[str, np.ndarray]] = {}
    for lab in labels.values():
        m = pool.mask(lab.video_id if scope == "video" else None, window_set)
        idx = np.flatnonzero(m)
        ov = (np.minimum(pool.end[idx], lab.end) - np.maximum(pool.start[idx], lab.start)
              >= overlap_threshold(lab.end - lab.start, min_overlap_s) - EPS)
        keys = [pool.keys[i] for i in idx]
        g = pool.groups[window_set]
        mg = g.get(lab.matched_key) if lab.matched_key else None
        preds = {"time": ov}
        if lab.described:
            preds["strict"] = np.array([k == lab.matched_key for k in keys])
            preds["group"] = np.array([g.get(k) == mg for k in keys]) & ov
        unit = np.array([g[k] for k in keys]) if collapse else np.array(keys)
        uniq, inv = np.unique(unit, return_inverse=True)
        n = np.bincount(inv, minlength=len(uniq))
        u_key = 1.0 - rng.random((shuffles, len(uniq))) ** (1.0 / n)
        draw = rng.random((shuffles, len(uniq)))
        ranks[lab.event_id] = {}
        for crit, pr in preds.items():
            p = np.bincount(inv, weights=pr.astype(float), minlength=len(uniq)) / n
            q = draw < p
            t = np.where(q, u_key, np.inf).min(axis=1)
            r = (u_key < t[:, None]).sum(axis=1) + 1
            ranks[lab.event_id][crit] = np.where(np.isfinite(t), r, K + 1)
    out = {}
    labs = list(labels.values())
    for crit in ("strict", "group"):
        d = [ranks[x.event_id][crit] for x in labs if x.described]
        for k in ks:
            out[f"{crit}_search_r@{k}"] = float(np.mean([(r <= k).mean() for r in d])) if d else float("nan")
            out[f"{crit}_e2e_r@{k}"] = float(np.mean([(ranks[x.event_id][crit] <= k).mean() if x.described else 0.0
                                                     for x in labs]))
        out[f"{crit}_search_mrr@{mrr_k}"] = float(np.mean([np.where(r <= mrr_k, 1.0 / r, 0).mean() for r in d]))
    for k in ks:
        out[f"time_r@{k}"] = float(np.mean([(ranks[x.event_id]["time"] <= k).mean() for x in labs]))
    return out


def joined_text_outcomes(pool: Pool, emb, labels: dict[str, Label], *, scope: str, k: int,
                         min_overlap_s: float) -> list[Outcome]:
    """Comparison: one vector per gate-kept window, embedding its events' texts joined; a hit if the
    window contains the matched caption (strict and group ranks are both that rule). In memory only."""
    wins: dict[tuple[str, int], list[int]] = {}
    for i, key in enumerate(pool.keys):
        if pool.kept[i]:
            wins.setdefault((pool.video[i], int(pool.window[i])), []).append(i)
    wkeys = sorted(wins)
    texts = ["; ".join(pool.text[i] for i in sorted(wins[w], key=lambda i: pool.keys[i])) for w in wkeys]
    wv = emb.embed_documents(texts)
    wvid = np.array([w[0] for w in wkeys])
    wstart = np.array([pool.start[wins[w][0]] for w in wkeys])
    wend = np.array([pool.end[wins[w][0]] for w in wkeys])
    members = [{pool.keys[i] for i in wins[w]} for w in wkeys]
    out = []
    for lab in labels.values():
        qv = emb.query_vector(lab.sentence).values
        cand = np.flatnonzero(wvid == lab.video_id) if scope == "video" else np.arange(len(wkeys))
        sim = wv[cand] @ qv
        order = cand[np.lexsort((cand, -sim))][:k]
        hits = tuple(S.Hit(f"{wkeys[j][0]}|{wkeys[j][1]}", wkeys[j][0], wkeys[j][1], float(wstart[j]),
                           float(wend[j]), "", float(wv[j] @ qv), None) for j in order)
        r_hit = next((r for r, j in enumerate(order, 1) if lab.matched_key in members[j]), None) if lab.described else None
        r_time = next((r for r, j in enumerate(order, 1)
                       if overlaps(wstart[j], wend[j], lab.start, lab.end, min_overlap_s)), None)
        out.append(Outcome(lab.event_id, lab.video_id, lab.described, r_hit, r_hit, r_time, hits))
    return out


def joined_random(pool: Pool, labels: dict[str, Label], *, scope: str, ks: list[int]) -> dict:
    """Random baseline for joined text: one correct window among N candidate windows -> min(k, N) / N."""
    wins = {(pool.video[i], int(pool.window[i])) for i in range(len(pool.keys)) if pool.kept[i]}
    out = {}
    for k in ks:
        vals = []
        for lab in labels.values():
            if not lab.described:
                continue
            n = sum(1 for w in wins if scope == "all" or w[0] == lab.video_id)
            vals.append(min(k, n) / n)
        out[f"group_search_r@{k}"] = float(np.mean(vals))
    return out


def repeat_share(outs: list[Outcome], pool: Pool, k: int, threshold: float) -> float:
    """Share of top-k slots whose event has cosine >= threshold with an earlier result in the same list."""
    pos = {key: i for i, key in enumerate(pool.keys)}
    slots = rep = 0
    for o in outs:
        v = [pool.vectors[pos[h.event_key]] for h in o.hits[:k]]
        for i in range(len(v)):
            slots += 1
            rep += any(float(v[i] @ v[j]) >= threshold for j in range(i))
    return rep / slots if slots else float("nan")


def boot(outs_a: list[Outcome], outs_b: list[Outcome], crit: str, k: int, metric: str, n: int, seed: int) -> dict:
    """Paired bootstrap by video of metric(a) - metric(b). metric: search (described only, each setting's own
    labels) | e2e (all events). Videos are resampled; both settings are scored on the same draw."""
    from anveshan.eval.caption_stats import paired_bootstrap

    def per_video(outs):
        d: dict[str, list] = {}
        for o in outs:
            r = getattr(o, f"rank_{crit}")
            hit = r is not None and r <= k
            d.setdefault(o.video_id, []).append((o.described, hit))
        return d

    pv = {"a": per_video(outs_a), "b": per_video(outs_b)}

    def stat(name, vids):
        rows = [x for v in vids for x in pv[name].get(v, [])]
        if metric == "search":
            rows = [h for dsc, h in rows if dsc]
            return float(np.mean(rows)) if rows else float("nan")
        return float(np.mean([dsc and h for dsc, h in rows]))

    vids = sorted({o.video_id for o in outs_a} | {o.video_id for o in outs_b})
    r = paired_bootstrap(vids, stat, n, seed, models=("a", "b"))
    r.pop("indices")
    r["tie"] = bool(r["ci_low"] <= 0 <= r["ci_high"])
    return r


def overlap_at(a: list, b: list) -> float:
    ka = [h.event_key for h in a]
    return len(set(ka) & {h.event_key for h in b}) / len(ka) if ka else float("nan")


def ann_checks(conn, s: Settings, emb, labels: dict[str, Label], tag: str) -> list[dict]:
    """Step 5: IVF / HNSW against flat (raw top 10, gated): share of flat's top 10 returned, rows returned
    under filters (iterative scan off and on), and p50/p99 latency of the search SQL alone, after warm-up."""
    import time

    r = s.eval.retrieval
    qs = [emb.query_vector(x.sentence) for x in labels.values()]
    vids = [x.video_id for x in labels.values()]
    rows = []
    for scope in ("video", "all"):
        kw = lambda i, scope=scope: {"caption_tag": tag, "window_set": "gated",
                        "video_id": vids[i] if scope == "video" else None}
        flat = [S.vector_candidates(conn, s, q, 10, method="flat", **kw(i)) for i, q in enumerate(qs)]
        for method in ("flat", "ivf", "hnsw"):
            row = {"tag": tag, "scope": scope, "method": method}
            for it in (("off", "relaxed_order") if method != "flat" else ("n/a",)):
                res = [S.vector_candidates(conn, s, q, 10, method=method, iterative_scan=None if it == "n/a" else it,
                                           **kw(i)) for i, q in enumerate(qs)]
                want = [min(10, len(f)) for f in flat]
                sfx = "" if it in ("n/a", "relaxed_order") else "_iter_off"
                row[f"top10_overlap{sfx}"] = float(np.mean([overlap_at(f, x) for f, x in zip(flat, res, strict=True)]))
                row[f"short_queries{sfx}"] = int(sum(len(x) < w for x, w in zip(res, want, strict=True)))
                row[f"rows_min{sfx}"] = int(min(len(x) for x in res))
            plan = S.explain(conn, s, qs[0], caption_tag=tag, method=method, k=10,
                             video_id=vids[0] if scope == "video" else None)
            S.check_plan(plan, method, emb.model_id)
            row["plan_check"] = "ok"
            for i in range(r.latency_warmup):
                S.vector_candidates(conn, s, qs[i % len(qs)], 10, method=method, **kw(i % len(qs)))
            lat = []
            for i in range(r.latency_runs):
                j = i % len(qs)
                t0 = time.perf_counter()
                S.vector_candidates(conn, s, qs[j], 10, method=method, **kw(j))
                lat.append(1000 * (time.perf_counter() - t0))
            row["p50_ms"], row["p99_ms"] = float(np.percentile(lat, 50)), float(np.percentile(lat, 99))
            rows.append(row)
    return rows


# ---------------------------------------------------------------- eval command

SCOPE_NAME = {"video": "one video", "all": "all videos"}
SET_NAME = {"gated": "gated", "all": "ungated"}


def pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def ci_text(b: dict) -> str:
    return (f"{100 * b['diff']:+.1f} pts [{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}]"
            + (" tie" if b["tie"] else ""))


def failure_cases(outs: list[Outcome], pool: Pool, labels: dict[str, Label], n: int, seed: int) -> list[dict]:
    import random

    text = dict(zip(pool.keys, pool.text, strict=True))
    miss = sorted((o for o in outs if o.described and (o.rank_group is None or o.rank_group > 5)),
                  key=lambda o: o.event_id)
    random.Random(seed).shuffle(miss)
    out = []
    for o in miss[:n]:
        lab = labels[o.event_id]
        out.append({"event_id": o.event_id, "time": f"{lab.start:g}–{lab.end:g} s", "query": lab.sentence,
                    "correct": f"{lab.matched_key.split('|')[2]} w{lab.matched_key.split('|')[3]}: "
                               f"{text[lab.matched_key]}",
                    "rank_group": o.rank_group, "rank_strict": o.rank_strict,
                    "top3": [(f"rerank {h.rerank_score:.3f}, " if h.rerank_score is not None else "") + f"cosine {h.score:.3f} {h.video_id} {h.start_s:g}–{h.end_s:g} s: {h.text}" for h in o.hits[:3]]})
    return out


def cmd_eval(s: Settings, args) -> int:
    import hashlib

    from anveshan.config import ROOT
    from anveshan.index.__main__ import compose_image

    r, cm = s.eval.retrieval, s.eval.caption_metrics
    run = start_run(s.paths.runs, run_folder("index", "eval", r.split), "retrieval")
    events, _ = load_events(s)
    caps = load_captions(s)
    labels = {"all": ungated_labels(s, events, caps)}
    gat, missing = gated_labels(s, events, caps, gated_items(s, events, caps))
    if any(missing.values()):
        raise SystemExit(f"gated labels missing judge results: {missing}; run `judge` first")
    labels["gated"] = gat
    conn = db.connect(s)
    emb = CachedEmbedder(make_embedder(s), conn)
    from anveshan.index.rerank import default_reranker

    reranker = default_reranker(s, conn, args.rerank)  # the default setting reranks when index.rerank is on
    tags = model_tags(s)
    K = max(max(r.ks), r.mrr_k)
    outs: dict[tuple, list[Outcome]] = {}
    pools = {m: load_pool(conn, s, tags[m], emb.model_id) for m in MODELS}

    def setting(m, scope, ws, variant="default"):
        key = (m, scope, ws, variant)
        if key not in outs:
            kw = {"scope": scope, "window_set": ws, "collapse": variant != "collapse_off", "k": K}
            if variant == "joined_text":
                outs[key] = joined_text_outcomes(pools[m], emb, labels[ws][m], scope=scope, k=K,
                                                 min_overlap_s=cm.min_overlap_s)
            else:
                method = variant if variant in ("keyword", "hybrid") else "flat"
                rr = reranker if variant in ("default", "collapse_off") else None
                outs[key] = run_setting(conn, s, emb, labels[ws][m], tags[m], method=method, reranker=rr, **kw)
            log.info("%s %s %s %s done", *key)
        return outs[key]

    # step 2: main table (+ random baseline), and step 3 comparisons on the gated default
    rows = []
    variants = ["default"] + (["no_rerank"] if reranker is not None else []) + [
        "keyword", "hybrid", "collapse_off", "joined_text"]
    for m in MODELS:
        for scope in ("video", "all"):
            for ws in ("gated", "all"):
                for v in (variants if ws == "gated" else ["default"]):
                    o = setting(m, scope, ws, v)
                    base = {"model": m, "tag": tags[m], "scope": scope, "window_set": ws, "variant": v}
                    rnd = (joined_random(pools[m], labels[ws][m], scope=scope, ks=r.ks) if v == "joined_text" else random_baseline(
                        pools[m], labels[ws][m], scope=scope, window_set=ws, collapse=v != "collapse_off", ks=r.ks,
                        mrr_k=r.mrr_k, shuffles=r.random_shuffles, seed=cm.seed, min_overlap_s=cm.min_overlap_s))
                    for crit in ("group", "strict"):
                        sc = scores(o, r.ks, r.mrr_k, crit)
                        rows.append({**base, "criterion": crit, **sc,
                                     **{f"random_{k_}": v_ for k_, v_ in rnd.items()
                                        if k_.startswith((crit + "_", "time_"))}})
    res = pl.DataFrame(rows, infer_schema_length=None)
    res.write_csv(run / "scores.csv")

    # step 4: paired bootstrap by video
    bs = []
    n, seed = cm.bootstrap_resamples, cm.seed
    for m in MODELS:
        for scope in ("video", "all"):
            d = setting(m, scope, "gated")
            for metric in ("search", "e2e"):
                bs.append({"model": m, "scope": scope, "comparison": "gated − ungated", "metric": f"{metric} r@5",
                           **boot(d, setting(m, scope, "all"), "group", 5, metric, n, seed)})
            for v in variants[1:]:
                bs.append({"model": m, "scope": scope, "comparison": f"{v} − default", "metric": "search r@5",
                           **boot(setting(m, scope, "gated", v), d, "group", 5, "search", n, seed)})
    boot_df = pl.DataFrame(bs)
    boot_df.write_csv(run / "bootstrap.csv")

    # step 5: IVF / HNSW
    ann = pl.DataFrame([row for m in MODELS for row in ann_checks(conn, s, emb, labels["gated"][m], tags[m])])
    ann.write_csv(run / "ann.csv")

    # step 6: repeats in the top 5, before and after collapse
    rep = pl.DataFrame([{"model": m, "scope": scope,
                         "repeat_share_collapse_off": repeat_share(setting(m, scope, "gated", "collapse_off"), pools[m],
                                                                   5, r.repeat_similarity),
                         "repeat_share_collapse_on": repeat_share(setting(m, scope, "gated"), pools[m], 5,
                                                                  r.repeat_similarity)}
                        for m in MODELS for scope in ("video", "all")])
    rep.write_csv(run / "repeats.csv")

    # step 7: failures (default, gated): per model 3 one-video and 2 all-video misses, seeded
    fails = {m: {sc: failure_cases(setting(m, sc, "gated"), pools[m], labels["gated"][m], nn, cm.seed)
                 for sc, nn in (("video", r.n_failures * 3 // 10), ("all", r.n_failures // 2 - r.n_failures * 3 // 10))}
             for m in MODELS}
    write_json_atomic(fails, run / "failures.json")

    # per-event outcomes
    pl.DataFrame([{"model": k[0], "scope": k[1], "window_set": k[2], "variant": k[3], "event_id": o.event_id,
                   "video_id": o.video_id, "described": o.described, "rank_strict": o.rank_strict,
                   "rank_group": o.rank_group, "rank_time": o.rank_time,
                   "top": [h.event_key for h in o.hits[:5]]} for k, v in outs.items() for o in v]
                 ).write_parquet(run / "outcomes.parquet")

    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    write_json_atomic({
        "git": git_info(), "config_sha256": sha(ROOT / "configs" / "default.yaml"),
        "inputs_sha256": {"ungated_judge_results": sha(r.ungated_judge_run / "judge_results.parquet"),
                          "gated_judge_results": sha(r.gated_judge_run / "judge_results.parquet"),
                          **{f"captions_{m}_events": sha(s.paths.captions / tags[m] / caption_grid(s) / r.split
                                                          / "events.parquet") for m in MODELS}},
        "gate_id": r.gate_id, "judge": {"model": s.judge.selected, "prompt_version": s.judge.prompt_version},
        "database": {**db.versions(conn), "image": compose_image()},
        "embedding_model": {emb.model_id: s.index.models[emb.model_id].model_dump()},
        "caption_tags": tags, "search": s.index.search.model_dump(), "keyword": s.index.keyword.model_dump(),
        "eval": r.model_dump(mode="json"), "seed": cm.seed, "bootstrap_resamples": n,
    }, run / "manifest.json")
    (run / "summary.md").write_text(summary_md(s, res, boot_df, ann, rep, fails, labels, tags, reranker))
    print(f"run: {run}")
    return 0


def _get(res: pl.DataFrame, **f) -> dict:
    d = res
    for k, v in f.items():
        d = d.filter(pl.col(k) == v)
    if d.height != 1:
        raise KeyError(f"{f}: {d.height} rows")
    return d.row(0, named=True)


def summary_md(s, res, boot_df, ann, rep, fails, labels, tags, reranker=None) -> str:
    r = s.eval.retrieval
    g = lambda m, sc, ws="gated", v="default", c="group": _get(
        res, model=m, scope=sc, window_set=ws, variant=v, criterion=c)
    L = ["# Stage 4: retrieval on dev", ""]
    name = {"gemini": "Gemini 3.8 Flash", "qwen": "Qwen3-VL-8B (x2-v2)"}
    for m in MODELS:
        v, a = g(m, "video"), g(m, "all")
        L.append(f"**{name[m]}** (`{tags[m]}`): when an event's sentence is described by a caption, search puts "
                 f"that caption (or a repeat of it) in the top 5 for **{pct(v['search_r@5'])}** of events searching "
                 f"one video and **{pct(a['search_r@5'])}** across all 32 videos; end to end, counting undescribed "
                 f"events as misses, {pct(v['e2e_r@5'])} and {pct(a['e2e_r@5'])} of all 239.")
        L.append("")
    rr_text = (f"reranked by `{reranker.model_id}` (top {s.index.rerank.top_n}; decision 0015), "
               if reranker is not None else "no reranking, ")
    L += [("Default: gated windows (decision 0010), `bge-large`, flat (exact) search, " + rr_text +
           "collapse on, `group` rule "
          "(the returned event is in the matched caption's group and its window overlaps the event by "
          f">= min(1 s, duration)). Random = expected score of a random ranking of the same candidates "
          f"({r.random_shuffles} shuffles). 95% intervals: paired bootstrap over videos; a `tie` interval includes 0."),
          "", "## Main table (recall@5)", "",
          ("| Captions | Scope | Windows | Caption recall | Search r@5 (group) | strict | random | End-to-end r@5 "
          "| random | Time-only r@5 | random |"), "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for sc in ("video", "all"):
            for ws in ("gated", "all"):
                x, xs = g(m, sc, ws), g(m, sc, ws, c="strict")
                L.append(f"| {m} | {SCOPE_NAME[sc]} | {SET_NAME[ws]} | {pct(x['caption_recall'])} ({x['n_described']}) "
                         f"| **{pct(x['search_r@5'])}** | {pct(xs['search_r@5'])} | {pct(x['random_group_search_r@5'])} "
                         f"| {pct(x['e2e_r@5'])} | {pct(x['random_group_e2e_r@5'])} | {pct(x['time_r@5'])} "
                         f"| {pct(x['random_time_r@5'])} |")
    L += ["", "### Other cut-offs (default, gated)", "",
          "| Captions | Scope | Search r@1 | r@5 | r@10 | MRR@10 | random r@1 / r@10 | End-to-end r@1 / r@10 |",
          "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for sc in ("video", "all"):
            x = g(m, sc)
            L.append(f"| {m} | {SCOPE_NAME[sc]} | {pct(x['search_r@1'])} | {pct(x['search_r@5'])} | "
                     f"{pct(x['search_r@10'])} | {x[f'search_mrr@{r.mrr_k}']:.3f} | "
                     f"{pct(x['random_group_search_r@1'])} / {pct(x['random_group_search_r@10'])} | "
                     f"{pct(x['e2e_r@1'])} / {pct(x['e2e_r@10'])} |")
    L += ["", "## What the gate costs", "",
          "| Captions | Scope | Metric | Gated − ungated |", "|---|---|---|---|"]
    for b in boot_df.filter(pl.col("comparison") == "gated − ungated").iter_rows(named=True):
        L.append(f"| {b['model']} | {SCOPE_NAME[b['scope']]} | {b['metric']} | {ci_text(b)} |")
    L += ["", "## Comparisons against the default (gated, search r@5, group rule)", "",
          "| Captions | Scope | Default | " + ("No rerank | " if reranker is not None else "")
          + "Keyword | Hybrid (RRF) | Collapse off | Joined window text |",
          "|---|---|---|---|---|---|---|" + ("---|" if reranker is not None else "")]
    comp = (["no_rerank"] if reranker is not None else []) + ["keyword", "hybrid", "collapse_off", "joined_text"]
    for m in MODELS:
        for sc in ("video", "all"):
            cells = []
            for v in comp:
                b = _get(boot_df, model=m, scope=sc, comparison=f"{v} − default")
                cells.append(f"{pct(g(m, sc, v=v)['search_r@5'])} ({ci_text(b)})")
            L.append(f"| {m} | {SCOPE_NAME[sc]} | {pct(g(m, sc)['search_r@5'])} | " + " | ".join(cells) + " |")
    L += ["", "| Captions | Scope | Random r@5: default (events, collapsed) | Random r@5: joined text (windows) |",
          "|---|---|---|---|"]
    for m in MODELS:
        for sc in ("video", "all"):
            L.append(f"| {m} | {SCOPE_NAME[sc]} | {pct(g(m, sc)['random_group_search_r@5'])} | "
                     f"{pct(g(m, sc, v='joined_text')['random_group_search_r@5'])} |")
    L += ["", ("Keyword = Postgres full-text search matching any query word, ranked by `ts_rank_cd` (term frequency "
          "and proximity, no IDF): **not BM25**. Hybrid = reciprocal-rank fusion (k = "
          f"{s.index.keyword.rrf_k}) of the keyword and flat vector rankings ({s.index.keyword.candidates} each); keyword and hybrid are not reranked. "
          "Joined window text = one vector per kept window from its events' texts joined, a hit if the window "
          "contains the matched caption (in memory, no schema change). Its candidates are windows, not events, so its random baseline differs: see the table below. "
          "Embedding models, embedded text and rerankers are compared in runs/index/experiments/ (decisions 0012, 0015)."), "",
          "## IVF and HNSW (gated, raw top 10 vs flat)", "",
          ("| Captions | Scope | Method | Share of flat's top 10 | Queries short of 10 rows (iterative scan off → on) "
          "| Fewest rows (off → on) | p50 / p99 ms |"), "|---|---|---|---|---|---|---|"]
    model_of = {tag: m for m, tag in tags.items()}
    for x in ann.iter_rows(named=True):
        if x["method"] == "flat":
            short, fewest = "0", str(x["rows_min"])
        else:
            short = f"{x['short_queries_iter_off']} → {x['short_queries']}"
            fewest = f"{x['rows_min_iter_off']} → {x['rows_min']}"
        L.append(f"| {model_of[x['tag']]} | {SCOPE_NAME[x['scope']]} | {x['method']} | {pct(x['top10_overlap'])} "
                 f"| {short} | {fewest} | {x['p50_ms']:.2f} / {x['p99_ms']:.2f} |")
    L += ["", ("Latency is the search SQL alone (query already embedded), after "
          f"{r.latency_warmup} warm-up queries, over {r.latency_runs} runs. At ~1,000 vectors per caption set this "
          "shows the methods work; it does not rank them."), "",
          f"## Repeats in the top 5 (cosine >= {r.repeat_similarity} with an earlier result)", "",
          "| Captions | Scope | Collapse off | Collapse on |", "|---|---|---|---|"]
    for x in rep.iter_rows(named=True):
        L.append(f"| {x['model']} | {SCOPE_NAME[x['scope']]} | {pct(x['repeat_share_collapse_off'])} "
                 f"| {pct(x['repeat_share_collapse_on'])} |")
    L += ["", "## Failures: described events missed in the top 5 (default, gated)", ""]
    for m in MODELS:
        for sc, cases in fails[m].items():
            for c in cases:
                L += [f"### {m}, {SCOPE_NAME[sc]}: `{c['event_id']}` ({c['time']})", "",
                      f"- **Query:** {c['query']}", (f"- **Correct caption:** {c['correct']} "
                      f"(group rank {c['rank_group'] or '>10'}, strict rank {c['rank_strict'] or '>10'})"),
                      "- **Top 3:**"] + [f"  {i}. {t}" for i, t in enumerate(c["top3"], 1)] + [
                      "- **Reason:** _(to fill in after review)_", ""]
    L += ["## Labels", "",
          "| Captions | Ungated described | Gated described |", "|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {sum(x.described for x in labels['all'][m].values())} / 239 "
                 f"| {sum(x.described for x in labels['gated'][m].values())} / 239 |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.retrieval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    j = sub.add_parser("judge")
    j.add_argument("--yes", action="store_true")
    sub.add_parser("reproduce")
    e = sub.add_parser("eval")
    e.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None,
                   help="rerank the default setting (default: index.rerank.enabled); needs the reranker server")
    args = ap.parse_args(argv)
    s = load_settings()
    return {"labels": cmd_labels, "judge": cmd_judge, "reproduce": cmd_reproduce, "eval": cmd_eval}[args.cmd](s, args)


if __name__ == "__main__":
    sys.exit(main())
