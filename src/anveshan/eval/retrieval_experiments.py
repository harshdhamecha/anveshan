"""Stage 4 follow-up experiments: which embedding model, embedded text and reranker (decisions 0012, 0015).

    uv run python -m anveshan.eval.retrieval_experiments embeddings    # model x embedded text x query instruction
    uv run python -m anveshan.eval.retrieval_experiments rerankers     # first stage x reranker x top_n x instruction
    uv run python -m anveshan.eval.retrieval_experiments diagnostics   # where the misses come from

Each writes runs/index/experiments/<command>/<split>/<ts_git>/: results.csv, bootstrap.csv, summary.md, manifest.json.

Same labels, hit rules and bootstrap as anveshan.eval.retrieval (gated windows, group rule; the stored
bge-large gated groups define what counts as a repeat, for every variant, so only the variant changes).
Search runs in memory with exact cosine ranking, i.e. what `flat` returns; `embeddings` checks this
against the database search first. Vectors come from the embedding cache and reranker scores from the
rerank cache, so a rerun needs a model server only for texts never seen before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass

import numpy as np
import polars as pl

from anveshan.config import ROOT, Settings, load_settings
from anveshan.eval import retrieval as R
from anveshan.eval.caption_metrics import load_captions, load_events, model_tags
from anveshan.index import db
from anveshan.index.embed import CachedEmbedder, make_embedder
from anveshan.index.rerank import make_reranker, rerank_hits
from anveshan.index.search import Hit, collapse_hits
from anveshan.ingest.runlog import git_info, run_folder, start_run, write_json_atomic

log = logging.getLogger("anveshan.eval.retrieval_experiments")
MODELS = R.MODELS
SCOPES = ("video", "all")
BASE_TEXT = "who_action_where"
K = 10


@dataclass
class Ctx:
    s: Settings
    conn: object
    labels: dict  # caption model -> {event_id: Label} (gated)
    tags: dict
    rows: dict  # caption model -> list of gate-kept event dicts, ordered by key
    groups: dict  # caption model -> {event_key: group_id} (bge-large, gated)


def context(s: Settings) -> Ctx:
    conn = db.connect(s)
    events, _ = load_events(s)
    caps = load_captions(s)
    gat, missing = R.gated_labels(s, events, caps, R.gated_items(s, events, caps))
    if any(missing.values()):
        raise SystemExit(f"gated labels missing judge results: {missing}; run anveshan.eval.retrieval judge")
    tags = model_tags(s)
    rows, groups = {}, {}
    for m in MODELS:
        cur = conn.execute(
            "SELECT e.event_key, e.video_id, e.window_idx, e.start_s, e.end_s, e.who, e.action, e.place, e.objects, "
            "w.scene, e.text FROM events e JOIN windows w USING (caption_tag, grid, video_id, window_idx) "
            "WHERE e.caption_tag = %s AND e.gate_kept ORDER BY e.event_key", (tags[m],))
        cols = [d.name for d in cur.description]
        rows[m] = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
        groups[m] = R.load_groups(conn, s.index.default_model, "gated", tags[m])
    return Ctx(s, conn, gat, tags, rows, groups)


def doc_text(template: str, r: dict) -> str:
    return template.format(who=r["who"].strip(), action=r["action"].strip(), where=r["place"].strip(),
                           objects=", ".join(r["objects"]) or "none", scene=(r["scene"] or "").strip())


def embedder(s: Settings, conn, model_id: str, instruction: str | None = None) -> CachedEmbedder:
    if instruction is not None:
        s = s.model_copy(deep=True)
        s.index.models[model_id].query_instruction = instruction
    return CachedEmbedder(make_embedder(s, model_id), conn)


def ranked(ctx: Ctx, m: str, qv: np.ndarray, dv: np.ndarray, scope: str, n_raw: int) -> list[list[Hit]]:
    """Per label (in order): the raw top n_raw events by exact cosine (ties by key), as Hits with groups."""
    rows, g = ctx.rows[m], ctx.groups[m]
    vid = np.array([r["video_id"] for r in rows])
    keys = np.array([r["event_key"] for r in rows])
    out = []
    for qi, lab in enumerate(ctx.labels[m].values()):
        cand = np.flatnonzero(vid == lab.video_id) if scope == "video" else np.arange(len(rows))
        sim = dv[cand] @ qv[qi]
        order = cand[np.lexsort((keys[cand], -sim))][:n_raw]
        out.append([Hit(rows[j]["event_key"], rows[j]["video_id"], rows[j]["window_idx"], rows[j]["start_s"],
                        rows[j]["end_s"], rows[j]["text"], float(dv[j] @ qv[qi]), g[rows[j]["event_key"]])
                    for j in order])
    return out


def outcomes(ctx: Ctx, m: str, hit_lists: list[list[Hit]], collapse: bool) -> list[R.Outcome]:
    mo = ctx.s.eval.caption_metrics.min_overlap_s
    return [R.outcome(lab, collapse_hits(h, K) if collapse else h[:K], ctx.groups[m], mo)
            for lab, h in zip(ctx.labels[m].values(), hit_lists, strict=True)]


def score_row(outs: list[R.Outcome], **key) -> dict:
    sc, st = R.scores(outs, [1, 5, 10], 10, "group"), R.scores(outs, [5], 10, "strict")
    return {**key, "r@1": sc["search_r@1"], "r@5": sc["search_r@5"], "r@10": sc["search_r@10"],
            "mrr@10": sc["search_mrr@10"], "strict_r@5": st["search_r@5"], "time_r@5": sc["time_r@5"],
            "n_described": sc["n_described"]}


def boot_row(a: list[R.Outcome], b: list[R.Outcome], k: int, s: Settings, **key) -> dict:
    cm = s.eval.caption_metrics
    r = R.boot(a, b, "group", k, "search", cm.bootstrap_resamples, cm.seed)
    return {**key, "metric": f"search r@{k}", "diff": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
            "tie": r["tie"]}


def pct(x) -> str:
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def ci(b: dict) -> str:
    return f"{100 * b['diff']:+.1f} [{100 * b['ci_low']:+.1f}, {100 * b['ci_high']:+.1f}]" + (" tie" if b["tie"] else "")


def manifest(ctx: Ctx, run, extra: dict) -> None:
    write_json_atomic({"git": git_info(), "config_sha256": hashlib.sha256(
        (ROOT / "configs" / "default.yaml").read_bytes()).hexdigest(), "caption_tags": ctx.tags,
        "gate_id": ctx.s.eval.retrieval.gate_id, "database": db.versions(ctx.conn),
        "repeats_defined_by": f"{ctx.s.index.default_model} gated groups", **extra}, run / "manifest.json")


# ---------------------------------------------------------------- embeddings


def check_matches_database(ctx: Ctx, outs_mem: list[R.Outcome], m: str) -> bool:
    """In-memory exact ranking == the database's flat search (same model, base text, collapse off)."""
    emb = embedder(ctx.s, ctx.conn, ctx.s.index.default_model)
    db_outs = R.run_setting(ctx.conn, ctx.s, emb, ctx.labels[m], ctx.tags[m], scope="video", window_set="gated",
                            collapse=False, k=K)
    return [(o.rank_group, o.rank_strict) for o in db_outs] == [(o.rank_group, o.rank_strict) for o in outs_mem]


def cmd_embeddings(s: Settings, args) -> int:
    x = s.eval.retrieval_experiments
    run = start_run(s.paths.runs, run_folder("index", "experiments", "embeddings", s.eval.retrieval.split),
                    "retrieval_experiments")
    ctx = context(s)
    settings = []  # (model, instruction name, instruction, text variant)
    for model_id, mcfg in s.index.models.items():
        for tv in x.text_variants:
            settings.append((model_id, "configured", mcfg.query_instruction, tv))
        for name, instr in x.query_instructions.get(model_id, {}).items():
            if instr != mcfg.query_instruction:
                settings.append((model_id, name, instr, BASE_TEXT))
    rows, outs = [], {}
    for model_id, iname, instr, tv in settings:
        emb = embedder(s, ctx.conn, model_id, instr)
        for m in MODELS:
            qv = emb.embed_queries([lab.sentence for lab in ctx.labels[m].values()])
            dv = emb.embed_documents([doc_text(x.text_variants[tv], r) for r in ctx.rows[m]])
            for sc in SCOPES:
                o = outcomes(ctx, m, ranked(ctx, m, qv, dv, sc, K), collapse=False)
                outs[(model_id, iname, tv, m, sc)] = o
                rows.append(score_row(o, embedding=model_id, instruction=iname, text=tv, captions=m, scope=sc))
        log.info("%s / %s / %s: %d texts embedded new", model_id, iname, tv, emb.misses)
    base = (s.index.default_model, "configured", BASE_TEXT)
    same_as_db = check_matches_database(ctx, outs[(*base, "gemini", "video")], "gemini")
    bs = [boot_row(o, outs[(*base, m, sc)], 5, s, embedding=k[0], instruction=k[1], text=k[2], captions=m, scope=sc)
          for (*k, m, sc), o in outs.items() if tuple(k) != base]
    res, bdf = pl.DataFrame(rows), pl.DataFrame(bs)
    res.write_csv(run / "results.csv")
    bdf.write_csv(run / "bootstrap.csv")
    L = ["# Embedding model, embedded text and query instruction (dev, gated)", "",
         f"In-memory exact ranking matches the database's flat search: **{same_as_db}** (Gemini, one video).", "",
         ("Search recall@5, group rule, collapse off; the difference is against "
         f"`{base[0]}` + `{BASE_TEXT}` with its configured instruction (95% paired bootstrap over videos)."), "",
         ("| Embedding | Query instruction | Embedded text | Gemini, one video | Gemini, all videos | Qwen, one video "
         "| Qwen, all videos |"), "|---|---|---|---|---|---|---|"]
    for model_id, iname, _, tv in settings:
        cells = []
        for m in MODELS:
            for sc in SCOPES:
                r = res.filter((pl.col("embedding") == model_id) & (pl.col("instruction") == iname)
                               & (pl.col("text") == tv) & (pl.col("captions") == m) & (pl.col("scope") == sc)).row(0, named=True)
                cell = pct(r["r@5"])
                if (model_id, iname, tv) != base:
                    b = bdf.filter((pl.col("embedding") == model_id) & (pl.col("instruction") == iname)
                                   & (pl.col("text") == tv) & (pl.col("captions") == m) & (pl.col("scope") == sc)).row(0, named=True)
                    cell += f" ({ci(b)})"
                cells.append(cell)
        L.append(f"| {model_id} | {iname} | {tv} | " + " | ".join(cells) + " |")
    L += ["", "Text templates: " + "; ".join(f"`{k}` = `{v}`" for k, v in x.text_variants.items()) + ".", "",
          "Query instructions: " + "; ".join(f"`{k}` = {json.dumps(v)}" for m_, d in x.query_instructions.items()
                                             for k, v in d.items()) + "."]
    (run / "summary.md").write_text("\n".join(L) + "\n")
    manifest(ctx, run, {"embedding_models": {k: v.model_dump() for k, v in s.index.models.items()},
                        "text_variants": x.text_variants, "query_instructions": x.query_instructions,
                        "in_memory_matches_database": same_as_db})
    print(f"run: {run}")
    return 0 if same_as_db else 1


# ---------------------------------------------------------------- rerankers


def cmd_rerankers(s: Settings, args) -> int:
    x, rr = s.eval.retrieval_experiments, s.index.rerank
    run = start_run(s.paths.runs, run_folder("index", "experiments", "rerankers", s.eval.retrieval.split),
                    "retrieval_experiments")
    ctx = context(s)
    n_max = max(x.rerank_top_n)
    variants = []  # (reranker id, instruction name, instruction)
    for rid, rcfg in rr.models.items():
        if rcfg.format == "qwen3":
            names = dict(x.rerank_instructions) or {"configured": rcfg.instruction}
            variants += [(rid, n, i) for n, i in names.items()]
        else:
            variants.append((rid, "plain", None))
    rows, outs = [], {}
    for emb_id in s.index.models:
        emb = embedder(s, ctx.conn, emb_id)
        for m in MODELS:
            qv = emb.embed_queries([lab.sentence for lab in ctx.labels[m].values()])
            dv = emb.embed_documents([r["text"] for r in ctx.rows[m]])
            sents = [lab.sentence for lab in ctx.labels[m].values()]
            for sc in SCOPES:
                raw = ranked(ctx, m, qv, dv, sc, n_max + 60)  # extra rows so collapse still finds 10 groups
                o = outcomes(ctx, m, raw, collapse=True)
                outs[(emb_id, "none", "-", 0, m, sc)] = o
                rows.append(score_row(o, embedding=emb_id, reranker="none", instruction="-", top_n=0, captions=m,
                                      scope=sc))
                for rid, iname, instr in variants:
                    rk = make_reranker(s, ctx.conn, rid, instr)
                    scores = [rk.score(q, [h.text for h in hl[:n_max]]) for q, hl in zip(sents, raw, strict=True)]
                    for n in x.rerank_top_n:
                        re = [rerank_hits(hl, sco[:n], n) for hl, sco in zip(raw, scores, strict=True)]
                        o = outcomes(ctx, m, re, collapse=True)
                        outs[(emb_id, rid, iname, n, m, sc)] = o
                        rows.append(score_row(o, embedding=emb_id, reranker=rid, instruction=iname, top_n=n,
                                              captions=m, scope=sc))
                    log.info("%s %s %s %s/%s: %d new reranker calls", emb_id, m, sc, rid, iname, rk.calls)
    default = (s.index.default_model, rr.model,
               next((n for r_, n, i in variants if r_ == rr.model and i == rr.models[rr.model].instruction), "plain"),
               rr.top_n)
    bs = []
    for (emb_id, rid, iname, n, m, sc), o in outs.items():
        if rid == "none":
            if emb_id != s.index.default_model:
                bs.append(boot_row(o, outs[(s.index.default_model, "none", "-", 0, m, sc)], 5, s, embedding=emb_id,
                                   reranker=rid, instruction=iname, top_n=n, captions=m, scope=sc,
                                   vs="default embedding, no rerank"))
            continue
        for k in (5, 1):
            bs.append(boot_row(o, outs[(emb_id, "none", "-", 0, m, sc)], k, s, embedding=emb_id, reranker=rid,
                               instruction=iname, top_n=n, captions=m, scope=sc, vs="same embedding, no rerank"))
        if (emb_id, rid, iname, n) != default and emb_id == default[0]:
            for k in (5, 1):
                bs.append(boot_row(outs[(*default, m, sc)], o, k, s, embedding=emb_id, reranker=rid, instruction=iname,
                                   top_n=n, captions=m, scope=sc, vs="chosen reranker minus this"))
    res, bdf = pl.DataFrame(rows), pl.DataFrame(bs)
    res.write_csv(run / "results.csv")
    bdf.write_csv(run / "bootstrap.csv")
    (run / "summary.md").write_text(rerank_summary(s, res, bdf, default))
    manifest(ctx, run, {"rerankers": {k: v.model_dump() for k, v in rr.models.items()},
                        "rerank_instructions": x.rerank_instructions, "top_n": x.rerank_top_n,
                        "chosen": dict(zip(("embedding", "reranker", "instruction", "top_n"), default, strict=True))})
    print(f"run: {run}")
    return 0


def rerank_summary(s: Settings, res: pl.DataFrame, bdf: pl.DataFrame, default: tuple) -> str:
    def get(df, **f):
        for k, v in f.items():
            df = df.filter(pl.col(k) == v)
        return df.row(0, named=True) if df.height else None

    L = ["# Rerankers (dev, gated, group rule, collapse after reranking)", "",
         (f"Chosen (`index.rerank`): **{default[1]}**, instruction `{default[2]}`, top {default[3]}, after "
         f"`{default[0]}`. The best mean search r@5 over the four caption-set × scope cells for this first stage:"), ""]
    means = (res.filter(pl.col("embedding") == default[0]).group_by("reranker", "instruction", "top_n")
             .agg(pl.col("r@5").mean().alias("mean_r5"), pl.col("r@1").mean().alias("mean_r1"))
             .sort("mean_r5", descending=True))
    L += ["| Reranker | Instruction | Top N | Mean r@5 | Mean r@1 |", "|---|---|---|---|---|"]
    for r in means.iter_rows(named=True):
        L.append(f"| {r['reranker']} | {r['instruction']} | {r['top_n'] or '—'} | {pct(r['mean_r5'])} | {pct(r['mean_r1'])} |")
    L += ["", "## Every setting: search r@5 / r@1 (change in r@5 vs the same embedding without reranking)", ""]
    cols = [(m, sc) for m in MODELS for sc in SCOPES]
    L += ["| Embedding | Reranker | Instruction | Top N | " + " | ".join(f"{m}, {R.SCOPE_NAME[sc]}" for m, sc in cols) + " |",
          "|---|---|---|---|" + "---|" * len(cols)]
    for key in res.select("embedding", "reranker", "instruction", "top_n").unique(maintain_order=True).iter_rows():
        f = dict(zip(("embedding", "reranker", "instruction", "top_n"), key, strict=True))
        cells = []
        for m, sc in cols:
            r = get(res, **f, captions=m, scope=sc)
            cell = f"{pct(r['r@5'])} / {pct(r['r@1'])}"
            b = get(bdf, **f, captions=m, scope=sc, metric="search r@5", vs="same embedding, no rerank")
            if b:
                cell += f" ({ci(b)})"
            cells.append(cell)
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3] or '—'} | " + " | ".join(cells) + " |")
    L += ["", "## Chosen reranker against each alternative (same first stage)", "",
          "| Alternative | Captions | Scope | r@5: chosen − alternative | r@1: chosen − alternative |", "|---|---|---|---|---|"]
    alt = bdf.filter(pl.col("vs") == "chosen reranker minus this")
    for key in alt.select("reranker", "instruction", "top_n").unique(maintain_order=True).iter_rows():
        for m, sc in cols:
            f = dict(zip(("reranker", "instruction", "top_n"), key, strict=True))
            b5 = get(alt, **f, captions=m, scope=sc, metric="search r@5")
            b1 = get(alt, **f, captions=m, scope=sc, metric="search r@1")
            L.append(f"| {key[0]} / {key[1]} / top {key[2]} | {m} | {R.SCOPE_NAME[sc]} | {ci(b5)} | {ci(b1)} |")
    L += ["", ("All rerank settings and both instructions were tried on dev and the best is reported, so the "
          "chosen setting's gain is optimistic until the test split confirms it.")]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- diagnostics


def cmd_diagnostics(s: Settings, args) -> int:
    x = s.eval.retrieval_experiments
    run = start_run(s.paths.runs, run_folder("index", "experiments", "diagnostics", s.eval.retrieval.split),
                    "retrieval_experiments")
    ctx = context(s)
    emb = embedder(s, ctx.conn, s.index.default_model)
    rows, L = [], ["# Where search misses come from (dev, gated, default embedding, no rerank, collapse on)", ""]
    ceil = ["| Captions | Scope | " + " | ".join(f"r@{k}" for k in x.ceiling_ks) + " |",
            "|---|---|" + "---|" * len(x.ceiling_ks)]
    misses, lengths = [], []
    edges = x.query_length_buckets
    for m in MODELS:
        labs = list(ctx.labels[m].values())
        qv = emb.embed_queries([lab.sentence for lab in labs])
        dv = emb.embed_documents([r["text"] for r in ctx.rows[m]])
        o = {}
        for sc in SCOPES:
            kmax = max(x.ceiling_ks)
            raw = ranked(ctx, m, qv, dv, sc, kmax * 3)
            mo = s.eval.caption_metrics.min_overlap_s
            o[sc] = [R.outcome(lab, collapse_hits(h, kmax), ctx.groups[m], mo) for lab, h in zip(labs, raw, strict=True)]
            d = [z.rank_group for z in o[sc] if z.described]
            ceil.append(f"| {m} | {R.SCOPE_NAME[sc]} | " + " | ".join(pct(R.recall(d, k)) for k in x.ceiling_ks) + " |")
            rows += [{"captions": m, "scope": sc, "k": k, "search_recall": R.recall(d, k)} for k in x.ceiling_ks]
        hit5 = {sc: {z.event_id: z.rank_group is not None and z.rank_group <= 5 for z in o[sc]} for sc in SCOPES}
        by = {z.event_id: z for z in o["all"]}
        desc = [lab for lab in labs if lab.described]
        miss_all = [lab for lab in desc if not hit5["all"][lab.event_id]]
        miss_v = [z for z in o["video"] if z.described and not hit5["video"][z.event_id]]
        misses.append({
            "captions": m, "described": len(desc), "missed_all_videos": len(miss_all),
            "of_which_found_in_own_video": sum(hit5["video"][lab.event_id] for lab in miss_all),
            "of_which_top1_other_video": sum(by[lab.event_id].hits[0].video_id != lab.video_id for lab in miss_all),
            "of_which_all_top5_other_videos": sum(all(h.video_id != lab.video_id for h in by[lab.event_id].hits[:5])
                                                  for lab in miss_all),
            "missed_one_video": len(miss_v),
            "of_which_right_moment_in_top5": sum(z.rank_time is not None and z.rank_time <= 5 for z in miss_v)})
        for lo, hi in zip([1] + [e + 1 for e in edges], edges + [10**6], strict=True):
            sel = [lab for lab in desc if lo <= len(lab.sentence.split()) <= hi]
            lengths.append({"captions": m, "words": f"{lo}–{hi}" if hi < 10**6 else f"{lo}+", "n": len(sel),
                            "r@5_one_video": float(np.mean([hit5["video"][lab.event_id] for lab in sel])) if sel else None,
                            "r@5_all_videos": float(np.mean([hit5["all"][lab.event_id] for lab in sel])) if sel else None})
    pl.DataFrame(rows).write_csv(run / "ceiling.csv")
    pl.DataFrame(misses).write_csv(run / "misses.csv")
    pl.DataFrame(lengths).write_csv(run / "query_length.csv")
    L += ["## Recall of the first stage at larger k (what a reranker of the top k could reach)", ""] + ceil
    L += ["", "## Misses", "", ("| Captions | Described | Missed across all videos | …found in own video's top 5 "
          "| …top 1 from another video | …all top 5 from other videos | Missed in one video | …right moment in top 5 |"),
          "|---|---|---|---|---|---|---|---|"]
    for r in misses:
        n = r["missed_all_videos"] or 1
        nv = r["missed_one_video"] or 1
        L.append(f"| {r['captions']} | {r['described']} | {r['missed_all_videos']} "
                 f"| {r['of_which_found_in_own_video']} ({r['of_which_found_in_own_video'] / n:.0%}) "
                 f"| {r['of_which_top1_other_video']} ({r['of_which_top1_other_video'] / n:.0%}) "
                 f"| {r['of_which_all_top5_other_videos']} ({r['of_which_all_top5_other_videos'] / n:.0%}) "
                 f"| {r['missed_one_video']} | {r['of_which_right_moment_in_top5']} "
                 f"({r['of_which_right_moment_in_top5'] / nv:.0%}) |")
    L += ["", "## Query length", "", "| Captions | Words | n | r@5, one video | r@5, all videos |", "|---|---|---|---|---|"]
    for r in lengths:
        L.append(f"| {r['captions']} | {r['words']} | {r['n']} | {pct(r['r@5_one_video'])} | {pct(r['r@5_all_videos'])} |")
    L += ["", ("Only the judge's one matched caption (and its repeats at the right time) counts as correct, so a "
          "top result from another video, or another caption of the right moment, is scored as a miss even when "
          "it answers the query. The all-videos numbers are a lower bound.")]
    (run / "summary.md").write_text("\n".join(L) + "\n")
    manifest(ctx, run, {"embedding_model": s.index.default_model})
    print(f"run: {run}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.eval.retrieval_experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("embeddings", "rerankers", "diagnostics"):
        sub.add_parser(c)
    args = ap.parse_args(argv)
    s = load_settings()
    if s.eval.retrieval_experiments is None:
        raise SystemExit("no eval.retrieval_experiments section in the config")
    return {"embeddings": cmd_embeddings, "rerankers": cmd_rerankers, "diagnostics": cmd_diagnostics}[args.cmd](s, args)


if __name__ == "__main__":
    sys.exit(main())
