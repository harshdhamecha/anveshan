"""Stage 7a Part A (anveshan.eval.metrics): scoring, checked against the primer's hand-worked examples."""

import pytest

from anveshan.eval import metrics as M

SHELVES = [(18.2, 25.2), (35.7, 48.0)]
THRESHOLDS = [0.3, 0.5, 0.7]


def question(type_, answer, id_="q", event=None, wording=None):
    level = {"anything": 0, "was_there": 0, "find": 1, "next": 2, "order": 2, "never": 3, "detail": 1}[type_]
    q = {"id": id_, "video": "v", "level": level, "type": type_, "answer": answer}
    return q | ({"event_id": event} if event else {}) | ({"wording": wording} if wording else {})


def time_q(spans=((10.0, 20.0),), type_="find", **kw):
    return question(type_, {"kind": "time", "spans": [list(s) for s in spans]}, **kw)


def yes_no_q(value, type_="order", **kw):
    return question(type_, {"kind": "yes_no", "value": value}, **kw)


def never_q(**kw):
    return question("never", {"kind": "not_found"}, **kw)


def at(start, end):
    return {"kind": "time", "start_s": start, "end_s": end}


def says(value):
    return {"kind": "yes_no", "value": value}


NOT_FOUND = {"kind": "not_found"}


# ---------------------------------------------------------------- IoU


@pytest.mark.parametrize(("answer", "expected"), [
    ((18, 26), 7.0 / 8.0),  # the primer's three examples
    ((12, 20), 1.8 / 13.2),
    ((18, 50), 7.0 / 32.0),
    ((18.2, 25.2), 1.0),
    ((0, 10), 0.0),  # before the event
    ((25.2, 30), 0.0),  # only touches its end
    ((10, 18.2), 0.0),  # only touches its start
])
def test_iou(answer, expected):
    assert M.iou(answer, SHELVES[0]) == pytest.approx(expected)
    assert M.iou(SHELVES[0], answer) == pytest.approx(expected)  # the order doesn't matter


def test_best_iou_takes_the_best_matching_moment():
    assert M.best_iou((18, 26), SHELVES) == pytest.approx(0.875)
    assert M.best_iou((36, 48), SHELVES) == pytest.approx(12 / 12.3)
    # covering both moments matches neither well: 12.3 / 32
    assert M.best_iou((18, 50), SHELVES) == pytest.approx(12.3 / 32)


def test_exactly_the_threshold_counts_despite_float_rounding():
    value = M.iou((0.0, 0.6), (0.3, 0.6))  # 0.5 on paper
    assert value == pytest.approx(0.5)
    assert M.reaches(value, 0.5) and M.reaches(0.5 - 1e-12, 0.5)
    assert not M.reaches(0.499, 0.5)


# ---------------------------------------------------------------- one question


@pytest.mark.parametrize(("q", "answer", "correct", "refusal"), [
    (time_q(), at(10, 20), True, False),
    (time_q(), at(30, 40), False, False),
    (time_q(), says("yes"), False, False),
    (time_q(), NOT_FOUND, False, True),
    (time_q(), None, False, False),
    (yes_no_q("yes"), says("yes"), True, False),
    (yes_no_q("yes"), says("no"), False, False),
    (yes_no_q("no"), says("no"), True, False),
    (yes_no_q("no"), at(10, 20), False, False),
    (yes_no_q("no"), NOT_FOUND, False, True),  # decision 4: not a way of saying "no"
    (yes_no_q("no"), None, False, False),
    (never_q(), NOT_FOUND, True, False),  # the right answer, so not a refusal
    (never_q(), at(10, 20), False, False),
    (never_q(), says("no"), False, False),
    (never_q(), None, False, False),
])
def test_every_question_and_answer_kind(q, answer, correct, refusal):
    s = M.score(q, answer, 0.5)
    assert (s.correct, s.refusal) == (correct, refusal)
    assert s.answer_kind == ("invalid" if answer is None else answer["kind"])
    assert (s.iou is not None) == (q["answer"]["kind"] == "time")


def test_a_time_question_without_a_time_answer_has_iou_0():
    assert [M.score(time_q(), a, 0.5).iou for a in (says("yes"), NOT_FOUND, None)] == [0.0, 0.0, 0.0]


def test_the_main_threshold_decides_correct():
    q, a = time_q(), at(10, 16)  # IoU 0.6
    assert M.score(q, a, 0.5).correct and not M.score(q, a, 0.7).correct


def test_unknown_kinds_are_errors_not_wrong_answers():
    with pytest.raises(ValueError, match="unknown answer kind"):
        M.score(time_q(), {"kind": "maybe"}, 0.5)
    with pytest.raises(ValueError, match="unknown correct answer"):
        M.score(question("find", {"kind": "count"}), NOT_FOUND, 0.5)


# ---------------------------------------------------------------- summary


def summary(pairs):
    rows = M.summarise([M.score(q, a, 0.5) for q, a in pairs], THRESHOLDS)
    return {(r["level"], r["type"], r["wording"]): r for r in rows}


def test_always_yes_gets_half_on_a_lopsided_type():
    qs = [yes_no_q("yes", "anything", id_=f"y{i}") for i in range(24)]
    qs += [yes_no_q("no", "anything", id_=f"n{i}") for i in range(8)]
    r = summary([(q, says("yes")) for q in qs])["0", "anything", "all"]
    assert (r["yes_accuracy"], r["no_accuracy"], r["balanced_accuracy"]) == (1.0, 0.0, 0.5)
    assert (r["n_questions"], r["n_events"], r["refusal_rate"]) == (32, 32, 0.0)


def test_always_not_found_is_perfect_on_never_and_useless_elsewhere():
    qs = [never_q(id_="a"), time_q(id_="b"), time_q(type_="next", id_="c"), yes_no_q("yes", id_="d"),
          yes_no_q("no", id_="e")]
    s = summary([(q, NOT_FOUND) for q in qs])
    assert s["3", "never", "all"]["not_found_rate"] == 1.0
    assert s["3", "never", "all"]["refusal_rate"] is None  # nothing to refuse wrongly
    assert s["1-2", "all", "all"]["refusal_rate"] == 1.0
    assert s["1", "find", "all"]["recall@0.3"] == 0.0
    assert s["2", "order", "all"]["balanced_accuracy"] == 0.0


def test_time_scores_by_wording_and_event_counts():
    pairs = [(time_q(id_="1e", event="1", wording="easy"), at(10, 20)),  # IoU 1.0
             (time_q(id_="1m", event="1", wording="medium"), at(10, 16)),  # 0.6
             (time_q(id_="1h", event="1", wording="hard"), at(10, 14)),  # 0.4
             (time_q(id_="2e", event="2", wording="easy"), None)]  # 0.0
    s = summary(pairs)
    r = s["1", "find", "all"]
    assert [r[f"recall@{t}"] for t in THRESHOLDS] == [0.75, 0.5, 0.25]
    assert r["mean_iou"] == pytest.approx(0.5)
    assert (r["n_questions"], r["n_events"], r["invalid_rate"]) == (4, 2, 0.25)
    assert s["1", "find", "easy"]["recall@0.5"] == 0.5
    assert s["1", "find", "hard"]["n_events"] == 1


def test_missing_numbers_are_none_not_zero():
    s = summary([(yes_no_q("yes"), says("yes"))])
    r = s["2", "order", "all"]
    assert r["yes_accuracy"] == 1.0 and r["no_accuracy"] is None and r["balanced_accuracy"] is None
    assert r["recall@0.5"] is None and r["mean_iou"] is None
    assert s["1-2", "all", "all"]["yes_accuracy"] is None  # refusals only: types aren't mixed


def test_a_question_scored_twice_is_an_error():
    s = M.score(time_q(), NOT_FOUND, 0.5)
    with pytest.raises(ValueError, match="twice"):
        M.summarise([s, s], THRESHOLDS)


def test_no_rows():
    assert M.summarise([], THRESHOLDS) == []


def test_detail_questions_are_scored_as_yes_or_no():
    qs = [(yes_no_q("yes", "detail", id_="a"), says("yes")), (yes_no_q("no", "detail", id_="b"), says("yes"))]
    r = summary(qs)["1", "detail", "all"]
    assert (r["yes_accuracy"], r["no_accuracy"]) == (1, 0)
