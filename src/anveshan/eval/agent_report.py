"""What an agent run did on the way to its answers (Stage 7b, Part E4): the extra part of the harness's summary.md."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from anveshan.eval import metrics as M

TIME_OUTCOMES = ("correct", "near-miss", "wrong moment", "saw it, refused", "never saw it", "invalid")


def time_outcome(question: dict, answer: dict | None, hits: Sequence[dict], sc: M.Score) -> str:
    """Where a question that asks for a time ended. "Never saw it": no tool result overlaps the right moment."""
    if sc.correct:
        return "correct"
    if answer is None:
        return "invalid"
    if not M.shows_moment(hits, question["answer"]["spans"]):
        return "never saw it"
    if answer["kind"] != "time":
        return "saw it, refused"
    return "near-miss" if sc.iou > 0 else "wrong moment"


def first_step_shown(question: dict, hits: Sequence[dict]) -> int | None:
    """The first step whose results overlap the right moment."""
    return min((h["step"] for h in hits if M.shows_moment([h], question["answer"]["spans"])), default=None)


def middle_and_p90(xs: Sequence[float]) -> tuple[float, float]:
    xs = sorted(xs)
    return xs[(len(xs) - 1) // 2], xs[-(-9 * len(xs) // 10) - 1]  # nearest rank: always a value that occurred


def counts(c: Counter) -> str:
    return ", ".join(f"{k} {n}" for k, n in c.most_common()) or "none"


def report_md(questions: list[dict], traces: list[dict], main_iou: float) -> str:
    if not traces:
        return ""
    by_id = {q["id"]: q for q in questions}
    results = [[r for x in tr["steps"] for r in x["results"]] for tr in traces]
    every = [r for rs in results for r in rs]

    def row(name: str, xs: list[float], fmt: str = "g") -> str:
        a, b = middle_and_p90(xs)
        return f"| {name} | {a:{fmt}} | {b:{fmt}} | {sum(xs):{fmt}} |"

    out = ["", "## What the agent did", "", "| Per question | Median | 90th percentile | Total |", "|---|---|---|---|",
           row("Steps (planner calls)", [len(tr["steps"]) for tr in traces]), row("Tool calls", [len(r) for r in results]),
           row("Planner cost, $", [tr["planner_cost_usd"] for tr in traces], ".4f"),
           row("Vision cost, $", [tr["vision_cost_usd"] for tr in traces], ".4f"), "",
           f"- Tools: {counts(Counter(r['tool'] for r in every))}",
           f"- Stopped because: {counts(Counter(tr['stop_reason'] for tr in traces))}",
           (f"- Repeated calls: {sum(r['repeat_of'] is not None for r in every)}; tool errors shown to the planner: "
           f"{counts(Counter(r['error_kind'] for r in every if r['error_kind']))}"),
           (f"- Input tokens Gemini had cached: {sum(tr['tokens_cached'] for tr in traces)} of {sum(tr['tokens_in'] for tr in traces)} "
           "(the cost above charges them in full)")]
    timed = [(by_id[tr["id"]], tr) for tr in traces if by_id[tr["id"]]["answer"]["kind"] == "time"]
    if timed:
        out += ["", f"| Time questions | {' | '.join(TIME_OUTCOMES)} |", "|" + "---|" * (1 + len(TIME_OUTCOMES))]
        for type_ in M.TIME_TYPES:
            c = Counter(time_outcome(q, tr["answer"], tr["hits"], M.score(q, tr["answer"], main_iou))
                        for q, tr in timed if q["type"] == type_)
            out.append(f"| {type_} | {' | '.join(str(c[x]) for x in TIME_OUTCOMES)} |")
        first = Counter(first_step_shown(q, tr["hits"]) for q, tr in timed)
        out += ["", "- The right moment was first shown in: " + ", ".join(
            f"step {k}: {first[k]}" for k in sorted(x for x in first if x)) + f"; never: {first[None]}"]
    fooled = [tr for tr in traces if by_id[tr["id"]]["type"] == "never" and tr["answer"] and tr["answer"]["kind"] == "time"]
    out.append(f"- \"Never\" questions answered with a time: {len(fooled)}; evidence cited: "
               + counts(Counter(h[0] for tr in fooled for h in tr["answer"]["evidence"])))
    return "\n".join(out) + "\n"
