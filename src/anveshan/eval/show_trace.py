"""Print one question of an agent run as a readable story (Stage 7b, Part E5).

    uv run python -m anveshan.eval.show_trace <run folder> <question id> [--system]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from anveshan.config import load_settings
from anveshan.eval import metrics as M
from anveshan.eval.agent_report import first_step_shown, time_outcome


def said(answer: dict | None) -> str:
    if answer is None:
        return "no valid answer"
    if answer["kind"] == "time":
        spans = answer.get("spans") or [(answer["start_s"], answer["end_s"])]
        return " or ".join(f"{a:.1f}–{b:.1f} s" for a, b in spans)
    return answer.get("value") or "not found"


def call_text(name: str, args: dict) -> str:
    return f"{name}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in args.items())})"


def story(question: dict, tr: dict, main_iou: float, system: bool = False) -> str:
    out = [f"QUESTION  {tr['question']}", f"          {question['id']}, video {question['video']}"]
    if system:
        out += ["", "SYSTEM PROMPT", tr["system"]]
    out += ["", "SENT", *("  " + x for x in tr["user"].splitlines())]
    for x in tr["steps"]:
        forced = f"  [forced: {x['forced']}]" if x["forced"] else ""
        out += ["", (f"STEP {x['step']}{forced}  {x['tokens_in']} tokens in, {x['tokens_out']} out ({x['tokens_thinking']} thinking), "
                     f"${x['cost_usd']:.4f}, {x['latency_s']:.1f} s")]
        if x["text"].strip():
            out.append(f"  planner says: {x['text'].strip()}")
        for c in x["calls"]:
            out.append(f"  planner asks: {call_text(c['name'], c['args'])}")
        if x["error"]:
            out.append(f"  REFUSED: {x['error']}")
        for r in x["results"]:
            out += [f"  {r['tool']} returns:", *("    " + line for line in r["text"].splitlines())]
    a, sc = tr["answer"], M.score(question, tr["answer"], main_iou)
    out += ["", f"ANSWER    {said(a)}"]
    if a:
        out += [f"  because {a['reason']}", f"  evidence: {', '.join(a['evidence']) or 'none'}"]
    out.append(f"CORRECT   {said(question['answer'])}")
    verdict = "right" if sc.correct else "wrong"
    if sc.iou is not None:
        step = first_step_shown(question, tr["hits"])
        verdict += (f", IoU {sc.iou:.2f} ({time_outcome(question, a, tr['hits'], sc)}; right moment "
                    + (f"first shown in step {step})" if step else "never shown)"))
    out += [f"RESULT    {verdict}", (f"          stopped: {tr['stop_reason']}; {len(tr['steps'])} steps, ${tr['cost_usd']:.4f}, "
                                   f"{tr['latency_s']:.0f} s")]
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m anveshan.eval.show_trace")
    p.add_argument("run", type=Path)
    p.add_argument("question_id")
    p.add_argument("--system", action="store_true", help="print the system prompt too")
    args = p.parse_args(argv)
    h = load_settings().eval.harness
    traces = {t["id"]: t for t in map(json.loads, (args.run / "traces.jsonl").read_text().splitlines())}
    if args.question_id not in traces:
        raise SystemExit(f"no such question in {args.run}; it has:\n" + "\n".join(sorted(traces)))
    if "steps" not in traces[args.question_id]:
        raise SystemExit(f"{args.run} is not an agent run")
    file = h.questions["dev"].parent / json.loads((args.run / "manifest.json").read_text())["questions"]["file"]
    questions = {q["id"]: q for q in json.loads(file.read_text())["questions"]}
    print(story(questions[args.question_id], traces[args.question_id], h.main_iou, args.system))
    return 0


if __name__ == "__main__":
    sys.exit(main())
