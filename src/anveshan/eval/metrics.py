"""Stage 7a: score answers to the question set (docs/concepts/rag-baseline-and-scoring.md).

Pure functions: no database, no model. RAG and the agent are scored by the same code.

A question is an item of eval/questions_<split>_v<N>.json. An answer is a dict with `kind` (time | yes_no |
not_found) and, depending on it, `start_s` + `end_s` or `value`. None means the system gave no valid answer: it
is wrong, but not a refusal. Questions that failed because a server was down must not be passed in at all.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

Span = tuple[float, float]

TIME_TYPES = ("find", "next")
YES_NO_TYPES = ("anything", "was_there", "order", "detail")
NEVER_TYPES = ("never",)
ANSWER_KINDS = ("time", "yes_no", "not_found")
INVALID = "invalid"  # answer_kind of a missing answer
EPS = 1e-9  # 12-26 s against 19-26 s is exactly 0.5; float rounding must not turn that into a miss


def iou(a: Span, b: Span) -> float:
    """Time covered by both / time covered by either. 0 when they don't overlap or only touch."""
    both = min(a[1], b[1]) - max(a[0], b[0])
    if both <= 0:
        return 0.0
    return both / (max(a[1], b[1]) - min(a[0], b[0]))


def best_iou(answer: Span, spans: Sequence[Span]) -> float:
    """IoU with the best-matching correct moment: any one of them is a right answer."""
    return max(iou(answer, s) for s in spans)


def reaches(value: float, threshold: float) -> bool:
    return value >= threshold - EPS


def shows_moment(hits: Sequence[dict], spans: Sequence[Span]) -> bool:
    """Does a caption's window overlap a correct moment by at least 1 s (or all of a shorter one)?"""
    return any(min(h["end_s"], b) - max(h["start_s"], a) >= min(1.0, b - a) - EPS for h in hits for a, b in spans)


FAILURES = ("correct", "not shown", "shown, refused", "shown, wrong time", "shown, other")


def failure(question: dict, answer: dict | None, hits: Sequence[dict], correct: bool) -> str:
    """Why a time question went wrong: the search never showed the moment, or the model didn't use it well."""
    if correct:
        return "correct"
    if not shows_moment(hits, question["answer"]["spans"]):
        return "not shown"
    kind = INVALID if answer is None else answer["kind"]
    return {"not_found": "shown, refused", "time": "shown, wrong time"}.get(kind, "shown, other")


def cited_windows_iou(question: dict, answer: dict | None, hits: Sequence[dict]) -> float | None:
    """IoU if the answer had been the whole windows of the captions it cites. None without a time or citation."""
    cited = [h for h in hits if answer and answer["kind"] == "time" and h["handle"] in answer["evidence"]]
    if not cited:
        return None
    return best_iou((min(h["start_s"] for h in cited), max(h["end_s"] for h in cited)), question["answer"]["spans"])


@dataclass(frozen=True)
class Score:
    """One scored question."""

    id: str
    event_id: str  # the wordings of one event share it; a level 0 question is its own event
    video: str
    level: int
    type: str
    wording: str | None
    expected: str  # time | yes | no | not_found
    answer_kind: str  # time | yes_no | not_found | invalid
    correct: bool  # time questions: at the main IoU threshold
    iou: float | None  # time questions only
    refusal: bool  # said not_found although the question has an answer


def score(question: dict, answer: dict | None, main_iou: float) -> Score:
    truth, kind = question["answer"], INVALID if answer is None else answer["kind"]
    if kind not in (*ANSWER_KINDS, INVALID):
        raise ValueError(f"{question['id']}: unknown answer kind {kind!r}")
    overlap = None
    if truth["kind"] == "time":
        overlap = best_iou((answer["start_s"], answer["end_s"]), truth["spans"]) if kind == "time" else 0.0
        expected, correct = "time", reaches(overlap, main_iou)
    elif truth["kind"] == "yes_no":
        expected = truth["value"]
        correct = kind == "yes_no" and answer["value"] == expected
    elif truth["kind"] == "not_found":
        expected, correct = "not_found", kind == "not_found"
    else:
        raise ValueError(f"{question['id']}: unknown correct answer {truth!r}")
    return Score(id=question["id"], event_id=question.get("event_id") or question["id"], video=question["video"],
                 level=question["level"], type=question["type"], wording=question.get("wording"), expected=expected,
                 answer_kind=kind, correct=correct, iou=overlap,
                 refusal=kind == "not_found" and expected != "not_found")


def _share(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _row(rows: list[Score], level: str, type_: str, wording: str, thresholds: Sequence[float]) -> dict:
    out = {"level": level, "type": type_, "wording": wording, "n_questions": len(rows),
           "n_events": len({r.event_id for r in rows}), "invalid_rate": _share([r.answer_kind == INVALID for r in rows])}
    out |= {f"recall@{t:g}": None for t in thresholds}
    out |= {"mean_iou": None, "yes_accuracy": None, "no_accuracy": None, "balanced_accuracy": None,
            "not_found_rate": None, "refusal_rate": None}
    types = {r.type for r in rows}
    if types <= set(TIME_TYPES):
        ious = [r.iou for r in rows]
        out |= {f"recall@{t:g}": _share([reaches(i, t) for i in ious]) for t in thresholds}
        out["mean_iou"] = sum(ious) / len(ious)
    elif types <= set(YES_NO_TYPES):
        yes = _share([r.correct for r in rows if r.expected == "yes"])
        no = _share([r.correct for r in rows if r.expected == "no"])
        out |= {"yes_accuracy": yes, "no_accuracy": no,
                "balanced_accuracy": None if yes is None or no is None else (yes + no) / 2}
    elif types <= set(NEVER_TYPES):
        out["not_found_rate"] = _share([r.correct for r in rows])
    if not types & set(NEVER_TYPES):
        out["refusal_rate"] = _share([r.refusal for r in rows])
    return out


def summarise(rows: Sequence[Score], thresholds: Sequence[float]) -> list[dict]:
    """One row per question type, then one per wording of it, then levels 1-2 together (wrongful refusals only).

    Numbers that don't apply to a type, or have no questions behind them, are None, never 0. There is no overall
    score: a share of correct times and a share of correct yes/no answers don't mean the same thing."""
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("a question was scored twice")
    unknown = {r.type for r in rows} - {*TIME_TYPES, *YES_NO_TYPES, *NEVER_TYPES}
    if unknown:
        raise ValueError(f"unknown question types: {sorted(unknown)}")
    out = []
    for level, type_ in sorted({(r.level, r.type) for r in rows}):
        group = [r for r in rows if (r.level, r.type) == (level, type_)]
        out.append(_row(group, str(level), type_, "all", thresholds))
        for w in ("easy", "medium", "hard"):
            if sub := [r for r in group if r.wording == w]:
                out.append(_row(sub, str(level), type_, w, thresholds))
    if both := [r for r in rows if r.level in (1, 2)]:
        out.append(_row(both, "1-2", "all", "all", thresholds) | {f"recall@{t:g}": None for t in thresholds}
                   | {"mean_iou": None, "yes_accuracy": None, "no_accuracy": None, "balanced_accuracy": None})
    return out
