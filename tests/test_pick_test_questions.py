import json
from collections import Counter

import pytest

from anveshan.config import ROOT
from scripts.pick_test_questions import fair_order, pick_videos

FULL = json.loads((ROOT / "eval/questions_test_v3.json").read_text())["questions"]
PICK = json.loads((ROOT / "eval/agent_test1000_v1.json").read_text())
BY_ID = {q["id"]: q for q in FULL}
ROWS = [BY_ID[i] for i in PICK["ids"]]


def test_whole_videos_and_none_of_the_held_out_ones():
    assert len(ROWS) == len(set(PICK["ids"])) == 1000
    videos, held_out = set(PICK["videos"]), set(PICK["held_out_videos"])
    assert not videos & held_out and videos | held_out == {q["video"] for q in FULL}
    assert set(PICK["ids"]) == {q["id"] for q in FULL if q["video"] in videos}


@pytest.mark.parametrize("of", [lambda q: q["type"], lambda q: q.get("wording")])
def test_shares_follow_the_full_set(of):
    full, part = Counter(map(of, FULL)), Counter(map(of, ROWS))
    for k in full:
        assert part[k] / len(ROWS) == pytest.approx(full[k] / len(FULL), abs=0.01)


def test_every_category_is_on_both_sides():
    for side in ("videos", "held_out_videos"):
        assert {q["category"] for q in FULL if q["video"] in PICK[side]} == {q["category"] for q in FULL}


def test_the_order_is_repeatable_and_its_start_is_fair():
    assert [q["id"] for q in fair_order(ROWS[::-1])] == PICK["ids"]
    first = Counter(q["type"] for q in ROWS[:500])
    for k, n in Counter(q["type"] for q in ROWS).items():
        assert abs(first[k] - n / 2) <= 2


def test_the_search_is_repeatable_and_exact():
    a, b = (pick_videos(FULL, 1000, starts=2, steps=3000) for _ in range(2))
    assert a == b and sum(q["video"] in a for q in FULL) == 1000
