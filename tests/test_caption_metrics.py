"""Stage 3b caption metrics: overlap rule, quiet-window rule, union-of-seconds false alarms,
paired bootstrap, and model-blind judge input."""

import re

import pytest

from anveshan.eval.caption_metrics import event_item
from anveshan.eval.caption_stats import (
    flags_person,
    intersect_seconds,
    is_quiet,
    paired_bootstrap,
    person_pattern,
    union_seconds,
)


def win(idx, start, end, events=(), status="ok", scene="a shop"):
    return {"window_idx": idx, "start": start, "end": end, "status": status, "scene": scene,
            "events": [dict(e) for e in events]}


EV = {"who": "a man", "action": "walks in", "objects": ["door"], "where": "at the entrance", "phase": "early"}
GRID = [win(0, 0, 8, [EV]), win(1, 6, 14, [EV]), win(2, 12, 20, [EV])]


def ev(start, end):
    return {"event_id": "V#0", "video_id": "V", "start": start, "end": end}


# ---------------------------------------------------------------- overlap rule


def test_overlap_long_event_needs_one_second():
    # 7.5-13.0: window 0 overlaps 0.5 s (excluded), window 1 5.5 s, window 2 1.0 s (exactly the minimum)
    it = event_item(ev(7.5, 13.0), GRID, 1.0, "qwen")
    assert it["window_idx"] == [1, 2]


def test_overlap_short_event_must_be_fully_inside():
    # 0.4 s event: min(1 s, 0.4 s) = 0.4 s, so only windows containing all of it count
    assert event_item(ev(7.8, 8.2), GRID, 1.0, "qwen")["window_idx"] == [1]  # window 0 holds only 0.2 s
    assert event_item(ev(6.5, 6.9), GRID, 1.0, "qwen")["window_idx"] == [0, 1]


def test_edge_case_statuses():
    assert event_item(ev(30, 35), GRID, 1.0, "qwen")["status"] == "no_window"
    empty = [win(0, 0, 8), win(1, 6, 14, status="failed")]
    it = event_item(ev(2, 10), empty, 1.0, "qwen")
    assert it["status"] == "no_captions" and it["n_windows"] == 2
    assert event_item(ev(2, 10), GRID, 1.0, "qwen")["status"] == "judge"


# ---------------------------------------------------------------- judge input is model-blind


def test_judge_input_identical_for_both_models():
    a = event_item(ev(2, 10), GRID, 1.0, "qwen")
    b = event_item(ev(2, 10), GRID, 1.0, "gemini")
    assert a["captions"] == b["captions"]  # same captions -> byte-identical text
    for name in ("qwen", "gemini", "Qwen", "Gemini"):
        assert name not in a["captions"]


def test_judge_input_same_layout_for_different_captions():
    other = [win(0, 0, 8, [{**EV, "who": "a woman", "objects": []}], scene="a street"),
             win(1, 6, 14, status="failed")]
    line = re.compile(r"^(Window \d\d:\d\d–\d\d:\d\d — (scene: .*|\(captioning failed\))|\(no events\)|"
                      r"\d+\. \[window \d\d:\d\d–\d\d:\d\d, (early|middle|late)\] .+ — .+ — .+ — .+)$")
    for caps in (GRID, other):
        text = event_item(ev(2, 10), caps, 1.0, "m")["captions"]
        assert all(line.match(x) for x in text.splitlines()), text


# ---------------------------------------------------------------- quiet window + person rule


@pytest.mark.parametrize("pconf,motion,quiet", [
    (None, 0.001, True),     # no person, gate would skip
    (0.39, 0.005, True),     # weak person below 0.4; motion == threshold does not pass (gate test is >)
    (0.40, 0.001, False),    # a person at exactly 0.4 counts
    (None, 0.0051, False),   # motion gate would keep it
    (None, None, True),      # null motion statistic never passes the gate
])
def test_quiet_rule(pconf, motion, quiet):
    assert is_quiet(pconf, motion, 0.4, 0.005) is quiet


def test_person_rule():
    pat = person_pattern(["person", "man", "people"])
    assert flags_person([{"who": "A man in red", "action": "walks"}], pat)
    assert not flags_person([{"who": "a mannequin", "action": "stands"}], pat)  # whole words only
    assert not flags_person([{"who": "a person", "action": "  "}], pat)       # action must be non-empty
    assert not flags_person([{"who": "a white car", "action": "drives"}], pat)


# ---------------------------------------------------------------- false alarms: union of seconds


def test_union_seconds_counts_overlap_once():
    assert union_seconds([(0, 8), (6, 14)]) == 14       # two flagged 8/6 windows = 14 s, not 16 s
    assert union_seconds([(0, 8), (6, 14), (20, 28)]) == 22
    assert union_seconds([]) == 0
    assert intersect_seconds([(0, 8), (6, 14)], [(10, 30)]) == 4
    # flagged seconds outside labelled anomalies = flagged - intersection
    assert union_seconds([(0, 14)]) - intersect_seconds([(0, 14)], [(2, 4), (3, 6)]) == 10


# ---------------------------------------------------------------- paired bootstrap


def test_bootstrap_resamples_same_videos_for_both_models():
    seen = []

    def stat(model, vids):
        seen.append((model, tuple(vids)))
        return {"qwen": 1.0, "gemini": 0.0}[model] * len(vids)

    vids = ["a", "b", "c", "d", "e"]
    b = paired_bootstrap(vids, stat, n=50, seed=1)
    calls = seen[2:]  # first two calls: the point estimate on all videos
    assert len(calls) == 100
    for (m1, s1), (m2, s2) in zip(calls[::2], calls[1::2]):
        assert (m1, m2) == ("qwen", "gemini") and s1 == s2
    # the draws really resample (with replacement), and follow the returned indices
    assert any(len(set(s)) < len(vids) for _, s in calls)
    assert [s for _, s in calls[::2]] == [tuple(vids[i] for i in row) for row in b["indices"]]
    assert b["diff"] == 5.0


def test_bootstrap_is_seeded():
    stat = lambda m, v: sum(map(ord, v)) * (1 if m == "qwen" else 0.5)
    a = paired_bootstrap(list("abcdef"), stat, 200, 7)
    b = paired_bootstrap(list("abcdef"), stat, 200, 7)
    assert (a["ci_low"], a["ci_high"]) == (b["ci_low"], b["ci_high"])
