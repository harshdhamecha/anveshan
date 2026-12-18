"""Event index CLI (Stage 4).

    docker compose up -d                                          # Postgres + pgvector (compose.yaml)
    uv run python -m anveshan.index build --tag gemini-3.8-flash --split dev [--models bge-large ...]
    uv run python -m anveshan.index search "a man breaks a car window" --tag gemini-3.8-flash [--video V]
        [--from 10 --to 60] [--all-windows] [--no-collapse] [--method flat|ivf|hnsw|keyword|hybrid] [-k 5] [--explain]
        [--rerank | --no-rerank]   # default index.rerank.enabled; needs the reranker server (anveshan.index.rerank)

`build` writes runs/index/build/<tag>/<grid>/<split>/<ts_git>/: manifest.json, counts.json and
grouping_<model>.md (10 random links and the 5 longest groups per window set).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from importlib.metadata import version

from anveshan.config import ROOT, load_settings
from anveshan.index import db
from anveshan.index.build import build, caption_grid, counts, links_report
from anveshan.index.embed import make_embedder
from anveshan.ingest.runlog import git_info, run_folder, start_run, write_json_atomic

log = logging.getLogger("anveshan.index")


def table_digest(conn, tag: str, grid: str, split: str) -> dict[str, str]:
    """sha256 of every stored row of this caption set, per table, in key order: equal digests = identical rows."""
    scope = ("FROM {t} x JOIN events e USING (event_key) JOIN videos v USING (video_id) "
             "WHERE e.caption_tag = %s AND e.grid = %s AND v.split = %s")
    queries = {
        "windows": "SELECT w.* FROM windows w JOIN videos v USING (video_id) WHERE w.caption_tag = %s AND w.grid = %s "
                   "AND v.split = %s ORDER BY w.video_id, w.window_idx",
        "events": "SELECT e.* FROM events e JOIN videos v USING (video_id) WHERE e.caption_tag = %s AND e.grid = %s "
                  "AND v.split = %s ORDER BY e.event_key",
        "event_embeddings": "SELECT x.event_key, x.model_id, x.embedding::text " + scope.format(t="event_embeddings")
                            + " ORDER BY 1, 2",
        "event_groups": "SELECT x.* " + scope.format(t="event_groups") + " ORDER BY 1, 2, 3",
    }
    out = {}
    for name, q in queries.items():
        h = hashlib.sha256()
        for row in conn.execute(q, (tag, grid, split)):
            h.update(repr(tuple(str(c) for c in row)).encode())
        out[name] = h.hexdigest()
    return out


def cmd_build(s, args) -> int:
    grid = caption_grid(s)
    models = args.models or [s.index.default_model]
    run = start_run(s.paths.runs, run_folder("index", "build", args.tag, grid, args.split), "build")
    conn = db.connect(s)
    embedders = [make_embedder(s, m) for m in models]
    cs, _, groups = build(conn, s, args.tag, args.split, embedders)
    c = counts(conn, args.tag, grid, args.split)
    digest = table_digest(conn, args.tag, grid, args.split)
    log.info("counts:\n%s", json.dumps(c, indent=1))
    for m, mg in groups.items():
        (run / f"grouping_{m}.md").write_text(links_report(cs, mg, args.links, args.longest, args.seed))
    write_json_atomic(c, run / "counts.json")
    write_json_atomic({
        "git": git_info(),
        "config_sha256": hashlib.sha256((ROOT / "configs" / "default.yaml").read_bytes()).hexdigest(),
        "caption_set": {"tag": args.tag, "grid": grid, "split": args.split},
        "inputs_sha256": cs.input_sha256,
        "gate": {"name": cs.gate_name, "kept_windows": sum(w["gate_kept"] for w in cs.windows),
                 "windows": len(cs.windows)},
        "database": {**db.versions(conn), "image": compose_image()},
        "embedding_models": {m: s.index.models[m].model_dump() for m in models},
        "text_template": s.index.text_template,
        "packages": {p: version(p) for p in ("fastembed", "onnxruntime", "psycopg", "pgvector", "polars")},
        "table_sha256": digest,
    }, run / "manifest.json")
    print(f"run: {run}")
    return 0


def cmd_search(s, args) -> int:
    from anveshan.index import search as srch
    from anveshan.index.embed import CachedEmbedder

    conn = db.connect(s)
    model = args.model or s.index.default_model
    filt = {"video_id": args.video, "window_set": "all" if args.all_windows else "gated",
            "t_range": (args.t_from, args.t_to) if args.t_from is not None or args.t_to is not None else None}
    if filt["t_range"] is not None:
        filt["t_range"] = (args.t_from or 0.0, args.t_to if args.t_to is not None else float("inf"))
    k = args.k or s.index.search.k
    method = args.method or s.index.search.method
    if method == "keyword":
        hits = srch.search_keyword(conn, s, args.query, caption_tag=args.tag, k=k, collapse=not args.no_collapse,
                                   model_id=model, **filt)
    else:
        emb = CachedEmbedder(make_embedder(s, model), conn)
        qv = emb.query_vector(args.query)
        if method == "hybrid":
            hits = srch.search_hybrid(conn, s, args.query, qv, caption_tag=args.tag, k=k,
                                      collapse=not args.no_collapse, **filt)
        else:
            from anveshan.index.rerank import default_reranker

            reranker = default_reranker(s, conn, args.rerank)
            hits = srch.search(conn, s, qv, caption_tag=args.tag, k=k, collapse=not args.no_collapse,
                               method=method, reranker=reranker, query_text=args.query, **filt)
            if reranker is not None:
                method = f"{method} + rerank {reranker.model_id} top {s.index.rerank.top_n}"
            if args.explain:
                print(srch.explain(conn, s, qv, caption_tag=args.tag, method=method,
                                   k=k * s.index.search.candidate_multiplier, **filt), "\n")
    print(f"{method} | {args.tag} | {model} | {filt['window_set']} | collapse {'off' if args.no_collapse else 'on'}")
    for i, h in enumerate(hits, 1):
        rep = f" (+{h.n_collapsed} repeats)" if h.n_collapsed else ""
        rr = f" rerank {h.rerank_score:.3f}" if h.rerank_score is not None else ""
        print(f"{i}. {h.score:.3f}{rr}  {h.video_id} {h.start_s:g}-{h.end_s:g}s  {h.text}{rep}")
    return 0


def compose_image() -> str | None:
    for line in (ROOT / "compose.yaml").read_text().splitlines():
        if line.strip().startswith("image:"):
            return line.split("image:", 1)[1].strip()
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m anveshan.index", description="Event index (Postgres + pgvector).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="load one caption set (tag + split) into the index")
    b.add_argument("--tag", required=True, help="caption tag, a folder under paths.captions")
    b.add_argument("--split", default="dev", choices=["dev", "test"])
    b.add_argument("--models", nargs="*", help="index.models keys to embed with (default index.default_model)")
    b.add_argument("--links", type=int, default=10, help="random links shown per window set")
    b.add_argument("--longest", type=int, default=5, help="longest groups shown per window set")
    b.add_argument("--seed", type=int, default=42)
    q = sub.add_parser("search", help="try a query by hand")
    q.add_argument("query")
    q.add_argument("--tag", required=True, help="caption tag")
    q.add_argument("--model", help="index.models key (default index.default_model)")
    q.add_argument("--video")
    q.add_argument("--from", dest="t_from", type=float)
    q.add_argument("--to", dest="t_to", type=float)
    q.add_argument("--all-windows", action="store_true", help="include gated-out windows")
    q.add_argument("--no-collapse", action="store_true")
    q.add_argument("--method", choices=["flat", "ivf", "hnsw", "keyword", "hybrid"])
    q.add_argument("-k", type=int)
    q.add_argument("--explain", action="store_true", help="print the query plan (vector methods)")
    q.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None,
                   help="rescore the top index.rerank.top_n with the reranker (default: index.rerank.enabled)")
    args = ap.parse_args(argv)
    s = load_settings()
    if s.index is None:
        raise SystemExit("no `index:` section in the config")
    from anveshan.index.rerank import RerankerUnavailable

    try:
        return {"build": cmd_build, "search": cmd_search}[args.cmd](s, args)
    except RerankerUnavailable as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    sys.exit(main())
