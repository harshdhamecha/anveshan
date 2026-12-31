"""Stage 7a: run a system on the question set, score it, and keep everything needed to see why.

    uv run python -m anveshan.eval.harness --system rag --vision gemini [--limit 20 | --videos A B] [--yes]
    uv run python -m anveshan.eval.harness --system agent --tools captions --questions-from eval/agent_dev40_v1.json --limit 20 …

Needs Postgres and the reranker (serving/serve.sh reranker). Writes runs/answers/<system>/<planner>/<caption
tag>/<split>/<timestamp>_<git>/: manifest.json, answers.jsonl, traces.jsonl (every question in full),
failures.jsonl, scores.parquet, summary.md. LangSmith gets a copy of the traces as far as its free plan goes.

A question that failed because a server was down is in failures.jsonl and is not scored. A run that is missing
questions (a server failed, it was interrupted, or it reached eval.harness.max_run_usd) is continued with

    uv run python -m anveshan.eval.harness --resume <run folder>

in the same folder and with the same settings; it is refused if the config, a prompt or the questions changed.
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

from anveshan.agent.all_captions import AllCaptions
from anveshan.agent.loop import Agent
from anveshan.agent.rag import Outcome, Rag
from anveshan.config import Settings, load_settings
from anveshan.eval import metrics as M
from anveshan.eval.agent_report import report_md
from anveshan.eval.langsmith_traces import (
    LangSmithTraces,
    LangSmithUnavailable,
    pick_traced,
    sent_this_month,
)
from anveshan.ingest.runlog import (
    git_info,
    log_to,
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
SYSTEMS = ("rag", "all_captions", "agent")
SEARCHING = ("rag", "agent")  # these need the reranker
# harness settings no answer depends on; the question file used is compared by its hash
RUN_ONLY = {"questions", "concurrency", "usd_per_question", "cost_confirm_usd", "max_run_usd"}


def load_questions(s: Settings, split: str) -> tuple[Path, list[dict]]:
    if split not in s.eval.harness.questions:
        raise SystemExit(f"no questions for split {split!r} in eval.harness.questions")
    path = s.eval.harness.questions[split]
    return path, json.loads(path.read_text())["questions"]


def group_videos(s: Settings, group: str) -> list[str]:
    return [v["video_id"] for v in json.loads(s.eval.harness.groups.read_text())[group]]


def from_file(questions: list[dict], path: Path) -> list[dict]:
    """The questions a file lists under `ids`, in its order, or its own `questions` (the detail set)."""
    doc = json.loads(path.read_text())
    if "questions" in doc:
        if any(q["split"] != "dev" for q in doc["questions"]):
            raise SystemExit("the harness only runs on dev; the test split is run once, in Stage 8")
        return doc["questions"]
    by_id = {q["id"]: q for q in questions}
    ids = doc["ids"]
    if missing := [i for i in ids if i not in by_id]:
        raise SystemExit(f"{path} lists {len(missing)} questions that don't exist, e.g. {missing[0]}")
    return [by_id[i] for i in ids]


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
            self.free.put_nowait((c, CachedEmbedder(inner, c), make_reranker(s, c) if s.index.rerank.enabled else None))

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
                        main_iou: float, max_usd: float = float("inf")) -> tuple[list[M.Score], list[dict]]:
    """Scores and infrastructure failures. Each question is written to disk as soon as it is done. Once `max_usd` is
    spent no new question starts; the ones left out are in neither list."""
    scores, failures, spent = [], [], 0.0

    def append(name: str, row: dict) -> None:
        with (run_dir / name).open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    async def one(q: dict) -> None:
        nonlocal spent
        res = await workers.free.get()
        if spent >= max_usd:
            workers.free.put_nowait(res)
            return
        at = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
        ls_id = None
        try:
            with traces.question(q) as (run, ls_id):
                out = await system(q["question"], workers.context(res, q["video"]))
                answer = out.answer.model_dump() if out.answer else None
                run.end(outputs={"answer": answer})
        except InfraError as e:
            spent += getattr(e, "cost_usd", 0.0)
            failures.append({"id": q["id"], "at": at, "error": str(e)})
            append("failures.jsonl", failures[-1])
            log.warning("%s failed: %s", q["id"], str(e)[:200])
            return
        finally:
            workers.free.put_nowait(res)
        sc = M.score(q, answer, main_iou)
        scores.append(sc)
        tr = out.trace
        spent += tr["cost_usd"]
        # the trace first: a question counts as answered, for --resume, once it is in answers.jsonl
        append("traces.jsonl", {"id": q["id"], "at": at, "expected": q["answer"], "langsmith_run_id": ls_id, **tr})
        append("answers.jsonl", {"id": q["id"], "at": at, "answer": answer, "correct": sc.correct, "iou": sc.iou,
                                 "hits": [{k: h[k] for k in ("event_key", "handle", "start_s", "end_s")}
                                          for h in tr.get("hits", [])],
                                 **{k: tr.get(k) for k in ("tokens_in", "tokens_out", "tokens_thinking", "cost_usd", "latency_s", "retries")},
                                 "langsmith_run_id": ls_id})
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
    if missing := n_asked - n:
        why = [f"{len(failures)} failed because a server was down, see failures.jsonl"] if failures else []
        if missing > len(failures):
            why.append(f"{missing - len(failures)} were not started: the run stopped at eval.harness.max_run_usd")
        out += [(f"**INCOMPLETE: {missing} of {n_asked} questions are missing** ({'; '.join(why)}). The scores cover "
                "the rest. Continue with --resume."), ""]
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
    p = s.models.planner[planner]
    if p.provider not in ("gemini", "llamacpp"):
        raise SystemExit(f"--thinking-level is for Gemini and llama.cpp planners, not {planner}")
    p = p.model_copy(update={"reasoning_effort": level} if p.provider == "llamacpp" else {"thinking_level": level, "thinking_budget": None})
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


# ---------------------------------------------------------------- systems, and what a run depends on


def make_system(s: Settings, name: str, planner: str, hits: dict | None, tools: str | None = None) -> Rag | Agent:
    from anveshan.agent.models import make_planner

    if name == "agent":
        return Agent(s, planner, make_planner(s, planner, max_tokens=s.agent.max_tokens), tools)
    if name == "all_captions":
        return AllCaptions(s, planner, make_planner(s, planner, max_tokens=s.all_captions.max_tokens))
    return Rag(s, planner, make_planner(s, planner, max_tokens=s.rag.max_tokens), saved_hits=hits)


def depends_on(s: Settings, name: str, planner: str, system: Rag | Agent, q_path: Path) -> dict:
    """Everything that can change an answer. Two parts of one run must agree on all of it (--resume)."""
    config = {"harness": s.eval.harness.model_dump(mode="json"), "planner": s.models.planner[planner].model_dump()}
    if name == "all_captions":
        config |= {"all_captions": s.all_captions.model_dump(), "window_set": s.tools.window_set}
    elif name == "agent":
        config |= {"agent": s.agent.model_dump(exclude={"tool_sets"}), "tool_set": list(system.tools),
                   "tools": s.tools.model_dump(mode="json", exclude={"eval"}), "rerank": s.index.rerank.model_dump(),
                   "sent_with_every_step": system.sent_with_every_step()}
    else:
        config |= {"rag": s.rag.model_dump(), "search": s.tools.search.model_dump(), "rerank": s.index.rerank.model_dump()}
    p = system.prompt
    return {"config": config, "prompt": {"name": p.name, "version": p.version, "sha256": p.sha256},
            "questions_sha256": hashlib.sha256(q_path.read_bytes()).hexdigest()}


def changed_since(man: dict, now: dict) -> list[str]:
    """What is different from the run's manifest, by name."""
    def comparable(x: dict) -> dict:
        cfg = {**x["config"], "harness": {k: v for k, v in x["config"]["harness"].items() if k not in RUN_ONLY}}
        return json.loads(json.dumps({**{f"config.{k}": v for k, v in cfg.items()}, "prompt": x["prompt"],
                                      "questions": x["questions_sha256"]}, default=str))

    a, b = comparable(man), comparable(now)
    return sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))


def read_jsonl(path: Path) -> list[dict]:
    """The rows of a run's file. A last line cut off by a crash is removed from the file."""
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    try:
        return [json.loads(x) for x in lines]
    except json.JSONDecodeError:
        rows = [json.loads(x) for x in lines[:-1]]  # broken anywhere else is a real problem: raise
        path.write_text("".join(x + "\n" for x in lines[:-1]))
        return rows


def resumed_args(args) -> tuple[argparse.Namespace, dict]:
    """The options the run was started with, and its manifest."""
    path = args.resume / "manifest.json"
    if not path.exists():
        raise SystemExit(f"no run at {args.resume}")
    man = json.loads(path.read_text())
    if "args" not in man:
        raise SystemExit(f"{args.resume} was made before --resume existed and can't be continued")
    old = {**vars(args), **man["args"]}
    for k in ("captions_from", "questions_from"):
        old[k] = Path(old[k]) if old.get(k) else None
    return argparse.Namespace(**{**old, "resume": args.resume, "yes": args.yes, "no_langsmith": args.no_langsmith}), man


async def main_async(args) -> int:
    from anveshan.agent.models import check_planner

    man = None
    if args.resume:
        args, man = resumed_args(args)
    s = load_settings()
    if args.system == "agent" and args.tools is None:
        args.tools = s.agent.main_tool_set
    args.planner = args.planner or s.models.main_planner
    changed = {k: v for k, v in {"prompt_version": args.prompt_version, "k": args.k,
                                    "caption_order": args.caption_order}.items() if v is not None}
    if args.system == "agent" and "prompt_version" in changed:
        planner = s.models.planner[args.planner].model_copy(update={"agent_prompt_version": changed.pop("prompt_version")})
        s = s.model_copy(update={"models": s.models.model_copy(update={"planner": s.models.planner | {args.planner: planner}})})
    if changed and args.system != "rag":
        raise SystemExit("--k and --caption-order are for --system rag, --prompt-version for rag and agent")
    name = f"agent-{args.tools}" if args.system == "agent" else args.system
    if args.system == "agent" and args.tools not in s.agent.tool_sets:
        raise SystemExit(f"--tools must be one of agent.tool_sets: {', '.join(s.agent.tool_sets)}")
    s = s.model_copy(update={"rag": s.rag.model_copy(update=changed)})
    if args.no_rerank:
        s = s.model_copy(update={"index": s.index.model_copy(update={"rerank": s.index.rerank.model_copy(update={"enabled": False})})})
    if args.thinking_level:
        s = with_thinking(s, args.planner, args.thinking_level)
    p = s.models.planner[args.planner]
    thinking = p.thinking_level or p.reasoning_effort or (f"effort {p.effort}" if p.provider == "claude_code" else "none" if p.thinking_budget is None else f"budget {p.thinking_budget}")
    if s.rag.k > s.tools.search.max_k:
        raise SystemExit(f"--k {s.rag.k} is above tools.search.max_k ({s.tools.search.max_k})")
    if args.captions_from and args.system != "rag":
        raise SystemExit("--captions-from reuses RAG's search results; it is for --system rag")
    h = s.eval.harness
    q_path, questions = load_questions(s, args.split)
    if args.questions_from:
        questions = from_file(questions, args.questions_from)[args.skip:][:args.limit]
        if "questions" in json.loads(args.questions_from.read_text()):
            q_path = args.questions_from  # its own questions: the manifest names and hashes this file
    else:
        questions = select(questions, limit=args.limit, videos=group_videos(s, args.group) if args.group else args.videos)
    tag = getattr(s.captioning, args.vision).tag
    hits = saved_hits(args.captions_from, questions, tag=tag, k=s.rag.k) if args.captions_from else None
    system = make_system(s, args.system, args.planner, hits, args.tools)
    depends = depends_on(s, args.system, args.planner, system, q_path)
    todo = questions
    if man:
        if diff := changed_since(man, depends):
            raise SystemExit(f"can't resume {args.resume}: changed since it started: {', '.join(diff)}")
        done = {a["id"] for a in read_jsonl(args.resume / "answers.jsonl")}
        todo = [q for q in questions if q["id"] not in done]
    est = 0 if p.provider != "gemini" else len(todo) * h.usd_per_question[name]
    print(f"{len(todo)} questions{f' left of {len(questions)}' if man else ''}, estimated ${est:.2f}")
    if est > h.cost_confirm_usd and not args.yes:
        print(f"above ${h.cost_confirm_usd:g}: run again with --yes to go ahead")
        return 2
    if not todo:
        print("nothing to do")
        return 0

    if args.system in SEARCHING and hits is None and not args.no_rerank:
        check_reranker(s)
    model_info = await check_planner(s, args.planner)
    at_once = min(h.concurrency, len(todo))
    if p.provider in ("claude_code", "llamacpp"):  # more would wait for a free process or server slot while their question's time runs out
        at_once = min(at_once, p.concurrency)
    workers = Workers(s, args.vision, args.split, at_once)  # fails here if Postgres is down
    meta = {"system": name, "planner": args.planner, "captions": tag, "split": args.split,
            "prompt_version": system.prompt.version, "thinking": thinking, "group": args.group or "any"}
    if args.system == "rag":
        meta |= {"k": s.rag.k, "caption_order": s.rag.caption_order}
    traces = LangSmithTraces(s, None, meta, set())
    if not args.no_langsmith:
        # the connection check is a trace too
        room = s.langsmith.monthly_traces - sent_this_month(s.paths.runs / "answers") - 1
        traced = pick_traced([q["id"] for q in todo], room)
        try:
            traces = LangSmithTraces.connect(s, meta, traced)
        except LangSmithUnavailable as e:
            raise SystemExit(f"{e}\nFix the key, or run with --no-langsmith (every trace is on disk anyway)") from None
        print(f"LangSmith: {len(traced)} of {len(todo)} traces will be sent ({max(room, 0)} left this month)")

    if man:
        run_dir = args.resume
        log_to(run_dir, "harness")
        man.setdefault("resumed", []).append({"at": datetime.datetime.now().isoformat(timespec="seconds"),
                                              "command": sys.argv, "git": git_info(), "questions_left": len(todo)})
    else:
        run_dir = start_run(s.paths.runs, run_folder("answers", name, args.planner, tag, args.split), "harness")
        man = {**meta, "captions_from": str(args.captions_from) if args.captions_from else None, "command": sys.argv,
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                        if k not in ("resume", "yes", "no_langsmith")},
               "git": git_info(), "questions": {"file": q_path.name, "n": len(questions)}, "model": model_info, **depends,
               "langsmith_project": None if args.no_langsmith else s.langsmith.project,
               "packages": package_versions(("langchain", "langchain-core", "langchain-google-genai", "langgraph", "langsmith"))}
    for noisy in ("httpx", "httpx2", "google_genai", "google_genai.models"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    traces.metadata["run"] = run_dir.name
    write_json_atomic(man, run_dir / "manifest.json")

    try:
        _, failures = await run_questions(todo, system, workers, traces, run_dir, h.main_iou, h.max_run_usd)
    finally:
        workers.close()
        ls = traces.finish()
    answers = read_jsonl(run_dir / "answers.jsonl")  # of every part of the run
    by_id = {a["id"]: a["answer"] for a in answers}
    scores = [M.score(q, by_id[q["id"]], h.main_iou) for q in questions if q["id"] in by_id]
    if scores:
        pl.DataFrame([asdict(x) for x in scores], infer_schema_length=None).write_parquet(run_dir / "scores.parquet")
    title = (f"{name}, {args.planner} planner, {tag} captions, {args.split} ({args.questions_from.name if args.questions_from else (args.group or 'any') + ' videos'}), "
             f"prompt v{system.prompt.version}, "
             + (f"top {s.rag.k}, {s.rag.caption_order} order, " if args.system == "rag" else "") + f"thinking {thinking}" + (", NO reranker" if args.no_rerank else ""))
    md = summary_md(title, M.summarise(scores, h.iou_thresholds), len(questions), failures, answers, h.iou_thresholds, ls)
    if args.system == "agent":
        traces_by_id = {t["id"]: t for t in read_jsonl(run_dir / "traces.jsonl")}  # a crash can leave a question twice
        md += report_md(questions, [traces_by_id[a["id"]] for a in answers], h.main_iou)
    else:
        md += "\n".join(checks_md(questions, answers, h.main_iou)) + "\n"
    (run_dir / "summary.md").write_text(md)
    print(md + f"\n{run_dir}")
    return 1 if len(answers) < len(questions) else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m anveshan.eval.harness")
    p.add_argument("--resume", type=Path, metavar="RUN", help="answer the questions this run is missing, in its folder")
    p.add_argument("--system", choices=SYSTEMS)
    p.add_argument("--tools", help="for --system agent: a tool set of agent.tool_sets (default: agent.main_tool_set)")
    p.add_argument("--vision", choices=("gemini", "qwen"), help="whose captions are searched")
    p.add_argument("--planner", help="a name in models.planner (default: models.main_planner)")
    p.add_argument("--split", default="dev")
    p.add_argument("--caption-order", choices=("match", "time"), help="instead of rag.caption_order")
    p.add_argument("--captions-from", type=Path, metavar="RUN", help="reuse this run's search results; no reranker needed")
    p.add_argument("--no-rerank", action="store_true", help="search without the reranker, e.g. when a local planner fills the GPU; "
                   "not comparable with runs that had it")
    p.add_argument("--k", type=int, help="captions given to the model, instead of rag.k")
    p.add_argument("--thinking-level", choices=("low", "medium", "high"), help="instead of the planner's own setting")
    p.add_argument("--prompt-version", type=int, help="another docs/prompts/rag_v<N>.md or agent_v<N>.md than the configured one")
    p.add_argument("--limit", type=int, help="this many questions, spread over every type and wording")
    p.add_argument("--skip", type=int, default=0, help="with --questions-from: leave out the file's first ones")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--questions-from", type=Path, metavar="FILE", help="the questions this file lists; --limit takes its first ones")
    pick.add_argument("--videos", nargs="+")
    pick.add_argument("--group", choices=("tuning", "check"), help="tune on one group of dev videos, confirm on the other")
    p.add_argument("--yes", action="store_true", help="run even above the cost limit")
    p.add_argument("--no-langsmith", action="store_true", help="traces on disk only")
    args = p.parse_args(argv)
    if not args.resume and not (args.system and args.vision):
        p.error("--system and --vision are required")
    if args.tools is not None and args.system != "agent":
        p.error("--tools is for --system agent")
    if args.resume:
        allowed = {"resume", "yes", "no_langsmith"}
        if extra := [k for k, v in vars(args).items() if k not in allowed and v != p.get_default(k)]:
            p.error(f"--resume uses the run's own options; leave out: {', '.join(extra)}")
    if args.skip < 0 or (args.skip and not args.questions_from):
        p.error("--skip needs --questions-from and can't be negative")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be at least 1")
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
