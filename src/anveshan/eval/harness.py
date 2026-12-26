"""Stage 7a: run a system on the question set, score it, and keep everything needed to see why.

    uv run python -m anveshan.eval.harness --system rag --vision gemini [--limit 20 | --videos A B] [--yes]

Needs Postgres and the reranker (serving/serve.sh reranker). Writes runs/answers/<system>/<planner>/<caption
tag>/<split>/<timestamp>_<git>/: manifest.json, answers.jsonl, traces.jsonl (every question in full),
failures.jsonl, scores.parquet, summary.md. LangSmith gets a copy of the traces as far as its free plan goes.

A question that failed because a server was down is in failures.jsonl and is not scored.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import json
import logging
import sys
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from pathlib import Path

import polars as pl

from anveshan.agent.rag import Outcome, Rag
from anveshan.config import Settings, load_settings
from anveshan.eval import metrics as M
from anveshan.eval.langsmith_traces import (
    LangSmithTraces,
    LangSmithUnavailable,
    pick_traced,
    sent_this_month,
)
from anveshan.ingest.runlog import (
    git_info,
    package_versions,
    run_folder,
    start_run,
    write_json_atomic,
)
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError

log = logging.getLogger("anveshan.eval.harness")

# A system gets the question's text and a context fixed to its video. It never gets the question's id, level, type,
# wording or answer.
System = Callable[[str, ToolContext], Awaitable[Outcome]]
SYSTEMS = ("rag",)


def load_questions(s: Settings, split: str) -> tuple[Path, list[dict]]:
    if split != "dev":
        raise SystemExit("the harness only runs on dev; the test split is run once, in Stage 8")
    path = s.eval.harness.questions[split]
    return path, json.loads(path.read_text())["questions"]


def group_videos(s: Settings, group: str) -> list[str]:
    return [v["video_id"] for v in json.loads(s.eval.harness.groups.read_text())[group]]


def select(questions: list[dict], *, limit: int | None = None, videos: list[str] | None = None) -> list[dict]:
    """`limit` takes turns over every type and wording, in a fixed shuffled order, preferring unused videos."""
    if videos:
        if unknown := set(videos) - {q["video"] for q in questions}:
            raise SystemExit(f"no questions about: {', '.join(sorted(unknown))}")
        questions = [q for q in questions if q["video"] in videos]
    if limit is None or limit >= len(questions):
        return questions
    groups = defaultdict(list)
    for q in sorted(questions, key=lambda q: hashlib.sha256(q["id"].encode()).hexdigest()):
        groups[q["level"], q["type"], q.get("wording")].append(q)
    out, used = [], defaultdict(int)
    while len(out) < limit:
        for key in sorted(groups, key=str):
            if groups[key] and len(out) < limit:
                q = min(groups[key], key=lambda q: used[q["video"]])  # min keeps the shuffled order on ties
                groups[key].remove(q)
                used[q["video"]] += 1
                out.append(q)
    return out


# ---------------------------------------------------------------- shared resources


class Workers:
    """One database connection per question running at a time: a search opens a transaction and changes settings
    inside it, so two searches must not share a connection. The embedding model is shared (it is read-only)."""

    def __init__(self, s: Settings, vision: str, split: str, n: int):
        from anveshan.index import db
        from anveshan.index.embed import CachedEmbedder, make_embedder
        from anveshan.index.rerank import make_reranker

        self.s, self.vision, self.split = s, vision, split
        inner = make_embedder(s)
        self.conns = [db.connect(s) for _ in range(n)]
        self.free: asyncio.Queue = asyncio.Queue()
        for c in self.conns:
            self.free.put_nowait((c, CachedEmbedder(inner, c), make_reranker(s, c)))

    def context(self, res, video: str) -> ToolContext:
        conn, emb, rr = res
        return ToolContext(self.s, conn, self.split, self.vision, video, emb, rr)

    def close(self) -> None:
        for c in self.conns:
            c.close()


def check_reranker(s: Settings) -> None:
    """Asks the server itself. A normal search could be answered from the score cache and hide that it is down."""
    from anveshan.index.rerank import RerankerUnavailable, format_pair, make_reranker

    if not s.index.rerank.enabled:
        raise SystemExit("index.rerank.enabled is false; the eval runs with the reranker on")
    r = make_reranker(s)
    try:
        r._post(*format_pair(r.cfg, "a man walks", ["a man walks"]))
    except RerankerUnavailable as e:
        raise SystemExit(f"{e}\nStart it with: serving/serve.sh reranker") from None


# ---------------------------------------------------------------- run


async def run_questions(questions: list[dict], system: System, workers, traces: LangSmithTraces, run_dir: Path,
                        main_iou: float) -> tuple[list[M.Score], list[dict]]:
    """Scores and infrastructure failures. Each question is written to disk as soon as it is done."""
    scores, failures = [], []

    def append(name: str, row: dict) -> None:
        with (run_dir / name).open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def one(q: dict) -> None:
        res = await workers.free.get()
        at = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        ls_id = None
        try:
            with traces.question(q) as (run, ls_id):
                out = await system(q["question"], workers.context(res, q["video"]))
                answer = out.answer.model_dump() if out.answer else None
                run.end(outputs={"answer": answer})
        except InfraError as e:
            failures.append({"id": q["id"], "at": at, "error": str(e)})
            append("failures.jsonl", failures[-1])
            log.warning("%s failed: %s", q["id"], str(e)[:200])
            return
        finally:
            workers.free.put_nowait(res)
        sc = M.score(q, answer, main_iou)
        scores.append(sc)
        tr = out.trace
        append("answers.jsonl", {"id": q["id"], "at": at, "answer": answer, "correct": sc.correct, "iou": sc.iou,
                                 "hits": [{k: h[k] for k in ("event_key", "handle", "start_s", "end_s")}
                                          for h in tr.get("hits", [])],
                                 **{k: tr.get(k) for k in ("tokens_in", "tokens_out", "tokens_thinking", "cost_usd", "latency_s", "retries")},
                                 "langsmith_run_id": ls_id})
        append("traces.jsonl", {"id": q["id"], "at": at, "expected": q["answer"], "langsmith_run_id": ls_id, **tr})
        if len(scores) % 50 == 0:
            log.info("%d / %d questions", len(scores), len(questions))

    async with asyncio.TaskGroup() as tg:  # a bug in one question stops the run; only InfraError is tolerated
        for q in questions:
            tg.create_task(one(q))
    order = {q["id"]: i for i, q in enumerate(questions)}
    return sorted(scores, key=lambda x: order[x.id]), failures


# ---------------------------------------------------------------- report


def pct(x: float | None) -> str:
    return "" if x is None else f"{100 * x:.0f}%"


def checks_md(questions: list[dict], answers: list[dict], main_iou: float) -> list[str]:
    """Stage 7a Part D: where time questions go wrong, own times against whole windows, and spelling."""
    by_id = {q["id"]: q for q in questions}
    pairs = [(by_id[a["id"]], a) for a in answers if by_id[a["id"]]["answer"]["kind"] == "time"]
    if not pairs:
        return []
    out = ["", "## Time questions: what went wrong", "", f"| Type | {' | '.join(M.FAILURES)} |",
           "|" + "---|" * (1 + len(M.FAILURES))]
    for type_ in M.TIME_TYPES:
        kinds = [M.failure(q, a["answer"], a["hits"], a["correct"]) for q, a in pairs if q["type"] == type_]
        out.append(f"| {type_} | {' | '.join(str(kinds.count(f)) for f in M.FAILURES)} |")
    own = [(a["iou"], w) for q, a in pairs if (w := M.cited_windows_iou(q, a["answer"], a["hits"])) is not None]
    if own:
        a, w = (sum(M.reaches(x[i], main_iou) for x in own) for i in (0, 1))
        out += ["", (f"Of {len(own)} time answers, {a} reach IoU {main_iou:g} with the model's own times and {w} would with the "
                    f"whole windows it cites.{' **Whole windows are better.**' if w > a else ''}")]
    typo = {t: [a["correct"] for q, a in pairs if q.get("wording") == "hard" and q["has_typo"] is t] for t in (True, False)}
    if all(typo.values()):
        out += ["", (f"Hard wording, correct with a spelling mistake: {sum(typo[True])} of {len(typo[True])}; without: "
                    f"{sum(typo[False])} of {len(typo[False])} (different questions, so only a hint).")]
    return out


def summary_md(title: str, rows: list[dict], n_asked: int, failures: list[dict], answers: list[dict],
               thresholds: list[float], langsmith: dict) -> str:
    n = len(answers)
    out = [f"# {title}", ""]
    if failures:
        out += [(f"**INCOMPLETE: {len(failures)} of {n_asked} questions are missing** (a server failed; see "
                "failures.jsonl). The scores cover the rest."), ""]
    cols = [f"recall@{x:g}" for x in thresholds]
    out += [(f"| Level | Type | Wording | Questions | Events | {' | '.join(f'IoU ≥ {x:g}' for x in thresholds)} | Mean IoU | "
            "Yes acc. | No acc. | Yes/no avg. | Not found | Refusals | Invalid |"), "|" + "---|" * (12 + len(cols))]
    for r in rows:
        out.append(f"| {r['level']} | {r['type']} | {r['wording']} | {r['n_questions']} | {r['n_events']} | "
                   + " | ".join(pct(r[c]) for c in cols)
                   + f" | {'' if r['mean_iou'] is None else format(r['mean_iou'], '.2f')} | "
                   + " | ".join(pct(r[c]) for c in ("yes_accuracy", "no_accuracy", "balanced_accuracy", "not_found_rate",
                                                    "refusal_rate", "invalid_rate")) + " |")
    if n:
        cost, lat = sum(a["cost_usd"] for a in answers), sorted(a["latency_s"] for a in answers)
        out += ["", f"- Cost: ${cost:.4f} in total, ${cost / n:.5f} per question",
                (f"- Tokens per question: {sum(a['tokens_in'] for a in answers) / n:.0f} in, "
                f"{sum(a['tokens_out'] for a in answers) / n:.0f} out"),
                f"- Latency: median {lat[n // 2]:.1f} s, slowest {lat[-1]:.1f} s",
                f"- Questions that needed a second try: {sum(a['retries'] > 0 for a in answers)}"]
    out.append(f"- Thinking tokens per question: {sum(a['tokens_thinking'] for a in answers) / n:.0f} (part of the output)")
    out.append(f"- LangSmith: {langsmith['sent']} traces sent, {langsmith['arrived']} arrived; all {n} on disk")
    return "\n".join(out) + "\n"


def with_thinking(s: Settings, planner: str, level: str) -> Settings:
    p = s.models.planner[planner].model_copy(update={"thinking_level": level, "thinking_budget": None})
    return s.model_copy(update={"models": s.models.model_copy(update={"planner": {**s.models.planner, planner: p}})})


def saved_hits(run: Path, questions: list[dict], *, tag: str, k: int) -> dict[tuple[str, str], list[dict]]:
    """An earlier run's search results for these questions; it must have searched the same captions with the same k."""
    man = json.loads((run / "manifest.json").read_text())
    if (man["captions"], man["config"]["rag"]["k"]) != (tag, k):
        raise SystemExit(f"{run} used {man['captions']} captions, top {man['config']['rag']['k']}; this run: {tag}, top {k}")
    traces = {t["id"]: t["hits"] for t in map(json.loads, (run / "traces.jsonl").read_text().splitlines())}
    if missing := [q["id"] for q in questions if q["id"] not in traces]:
        raise SystemExit(f"{run} has no captions for {len(missing)} of the questions, e.g. {missing[0]}")
    return {(q["video"], q["question"]): traces[q["id"]] for q in questions}


async def main_async(args) -> int:
    from anveshan.agent.models import check_planner, make_planner

    s = load_settings()
    changed = {k: v for k, v in {"prompt_version": args.prompt_version, "k": args.k,
                                    "caption_order": args.caption_order}.items() if v is not None}
    s = s.model_copy(update={"rag": s.rag.model_copy(update=changed)})
    if args.thinking_level:
        s = with_thinking(s, args.planner, args.thinking_level)
    p = s.models.planner[args.planner]
    thinking = p.thinking_level or (f"effort {p.effort}" if p.provider == "claude_code" else "none" if p.thinking_budget is None else f"budget {p.thinking_budget}")
    if s.rag.k > s.tools.search.max_k:
        raise SystemExit(f"--k {s.rag.k} is above tools.search.max_k ({s.tools.search.max_k})")
    h = s.eval.harness
    q_path, questions = load_questions(s, args.split)
    questions = select(questions, limit=args.limit,
                       videos=group_videos(s, args.group) if args.group else args.videos)
    est = 0 if p.provider != "gemini" else len(questions) * h.usd_per_question[args.system]
    print(f"{len(questions)} questions, estimated ${est:.2f}")
    if est > h.cost_confirm_usd and not args.yes:
        print(f"above ${h.cost_confirm_usd:g}: run again with --yes to go ahead")
        return 2

    tag = getattr(s.captioning, args.vision).tag
    hits = saved_hits(args.captions_from, questions, tag=tag, k=s.rag.k) if args.captions_from else None
    if hits is None:
        check_reranker(s)
    model_info = await check_planner(s, args.planner)
    workers = Workers(s, args.vision, args.split, min(h.concurrency, len(questions)))  # fails here if Postgres is down
    folder = run_folder("answers", args.system, args.planner, tag, args.split)
    meta = {"system": args.system, "planner": args.planner, "captions": tag, "split": args.split,
            "prompt_version": s.rag.prompt_version, "k": s.rag.k,
            "caption_order": s.rag.caption_order, "thinking": thinking, "group": args.group or "any"}
    traces = LangSmithTraces(s, None, meta, set())
    if not args.no_langsmith:
        # the connection check is a trace too
        room = s.langsmith.monthly_traces - sent_this_month(s.paths.runs / "answers") - 1
        traced = pick_traced([q["id"] for q in questions], room)
        try:
            traces = LangSmithTraces.connect(s, meta, traced)
        except LangSmithUnavailable as e:
            raise SystemExit(f"{e}\nFix the key, or run with --no-langsmith (every trace is on disk anyway)") from None
        print(f"LangSmith: {len(traced)} of {len(questions)} traces will be sent ({max(room, 0)} left this month)")

    run_dir = start_run(s.paths.runs, folder, "harness")
    for noisy in ("httpx", "httpx2", "google_genai", "google_genai.models"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    traces.metadata["run"] = run_dir.name
    rag = Rag(s, args.planner, make_planner(s, args.planner, max_tokens=s.rag.max_tokens), saved_hits=hits)
    write_json_atomic({
        **meta, "captions_from": str(args.captions_from) if args.captions_from else None, "command": sys.argv, "git": git_info(), "questions": {"file": q_path.name, "n": len(questions)},
        "model": model_info, "prompt": {"name": "rag", "version": rag.prompt.version, "sha256": rag.prompt.sha256},
        "config": {"rag": s.rag.model_dump(), "harness": h.model_dump(mode="json"), "search": s.tools.search.model_dump(),
                   "rerank": s.index.rerank.model_dump(), "planner": s.models.planner[args.planner].model_dump()},
        "langsmith_project": None if args.no_langsmith else s.langsmith.project,
        "packages": package_versions(("langchain", "langchain-core", "langchain-google-genai", "langgraph", "langsmith")),
    }, run_dir / "manifest.json")

    try:
        scores, failures = await run_questions(questions, rag, workers, traces, run_dir, h.main_iou)
    finally:
        workers.close()
        ls = traces.finish()
    f = run_dir / "answers.jsonl"
    answers = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    if scores:
        pl.DataFrame([asdict(x) for x in scores], infer_schema_length=None).write_parquet(run_dir / "scores.parquet")
    md = summary_md(f"{args.system}, {args.planner} planner, {tag} captions, {args.split} ({args.group or 'any'} videos), "
                    f"prompt v{s.rag.prompt_version}, top {s.rag.k}, {s.rag.caption_order} order, "
                    f"thinking {thinking}",
                    M.summarise(scores, h.iou_thresholds), len(questions), failures, answers, h.iou_thresholds, ls)
    md += "\n".join(checks_md(questions, answers, h.main_iou)) + "\n"
    (run_dir / "summary.md").write_text(md)
    print(md + f"\n{run_dir}")
    return 1 if failures else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m anveshan.eval.harness")
    p.add_argument("--system", choices=SYSTEMS, required=True)
    p.add_argument("--vision", choices=("gemini", "qwen"), required=True, help="whose captions are searched")
    p.add_argument("--planner", default="gemini", help="a name in models.planner")
    p.add_argument("--split", default="dev")
    p.add_argument("--caption-order", choices=("match", "time"), help="instead of rag.caption_order")
    p.add_argument("--captions-from", type=Path, metavar="RUN", help="reuse this run's search results; no reranker needed")
    p.add_argument("--k", type=int, help="captions given to the model, instead of rag.k")
    p.add_argument("--thinking-level", choices=("low", "medium", "high"), help="instead of the planner's own setting")
    p.add_argument("--prompt-version", type=int, help="another docs/prompts/rag_v<N>.md than the configured one")
    p.add_argument("--limit", type=int, help="this many questions, spread over every type and wording")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--videos", nargs="+")
    pick.add_argument("--group", choices=("tuning", "check"), help="tune on one group of dev videos, confirm on the other")
    p.add_argument("--yes", action="store_true", help="run even above the cost limit")
    p.add_argument("--no-langsmith", action="store_true", help="traces on disk only")
    args = p.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
