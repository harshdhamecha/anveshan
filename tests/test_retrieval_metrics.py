"""Stage 4 Part E (anveshan.eval.retrieval): numbering replay, hit rules, metrics and random baseline,
checked against hand-worked examples."""

import numpy as np
import pytest

from anveshan.eval import retrieval as R
from anveshan.index.search import Hit


def win(idx, start, events, status="ok"):
    return {"window_idx": idx, "start": start, "end": start + 8, "status": status, "scene": "s",
            "events": [{"who": "w", "action": a, "objects": [], "where": "x", "phase": "middle"} for a in events]}


def test_caption_keys_follow_format_captions_numbering():
    from anveshan.eval.judge import format_captions

    windows = [win(0, 0, ["a", "b"]), win(1, 6, [], status="failed"), win(2, 12, ["c"]), win(3, 18, ["d"])]
    # event 10-16 s overlaps windows 1 (6-14) and 2 (12-20) by >= 1 s, not 0 (0-8) or 3 (18-26)
    keys = R.caption_keys(windows, 10.0, 16.0, 1.0, "tag", "W8_S6", "v")
    _, n = format_captions([windows[1], windows[2]])
    assert keys == ["tag|W8_S6|v|2|0"] and len(keys) == n  # the failed window adds no number


def test_to_label_maps_matched_event_and_checks_the_count():
    ev = {"event_id": "v#0", "video_id": "v", "start": 2.0, "end": 9.0, "sentence": "s"}
    windows = [win(0, 0, ["a", "b"]), win(1, 6, ["c"])]
    lab = R.to_label(ev, "judge", True, 3, 3, windows, 1.0, "t", "W8_S6")
    assert lab.described and lab.matched_key == "t|W8_S6|v|1|0"
    with pytest.raises(ValueError, match="replayed 3 captions, judge saw 4"):
        R.to_label(ev, "judge", True, 1, 4, windows, 1.0, "t", "W8_S6")
    assert R.to_label(ev, "no_captions", None, None, 3, windows, 1.0, "t", "W8_S6").described is False


def hit(key, start):
    return Hit(key, "v", 0, start, start + 8, "", 0.5, None)


def test_strict_group_and_time_ranks():
    # true event 20-22 s; matched caption m (window 18-26); g2 is m's repeat in window 24-32 (overlap 0 s)
    lab = R.Label("v#1", "v", 20.0, 22.0, "s", "judge", True, "m")
    groups = {"m": "G", "g1": "G", "g2": "G", "x": "X"}
    hits = [hit("x", 18), hit("g2", 24), hit("g1", 12), hit("m", 18)]
    o = R.outcome(lab, hits, groups, 1.0)
    # x overlaps in time (rank 1) but is another group; g2 is in the group but doesn't overlap;
    # g1 (12-20) is in the group but overlaps only 0 s; m is rank 4
    assert (o.rank_time, o.rank_group, o.rank_strict) == (1, 4, 4)
    hits2 = [hit("g1", 16), hit("m", 18)]  # g1 now 16-24: in the group and overlapping
    o2 = R.outcome(lab, hits2, groups, 1.0)
    assert (o2.rank_group, o2.rank_strict) == (1, 2)


def test_recall_mrr_and_scores_hand_worked():
    # described events with first-correct ranks 2, none, 1; plus one undescribed event
    ranks = [2, None, 1]
    assert R.recall(ranks, 1) == pytest.approx(1 / 3)
    assert R.recall(ranks, 5) == pytest.approx(2 / 3)
    assert R.mrr(ranks, 10) == pytest.approx((0.5 + 0 + 1) / 3)
    outs = [R.Outcome(f"e{i}", "v", d, r, r, t, ()) for i, (d, r, t) in
            enumerate([(True, 2, 2), (True, None, 7), (True, 1, 1), (False, None, None)])]
    sc = R.scores(outs, [1, 5], 10)
    assert sc["caption_recall"] == 0.75
    assert sc["search_r@5"] == pytest.approx(2 / 3)
    assert sc["e2e_r@5"] == pytest.approx(2 / 4)
    assert sc["time_r@5"] == pytest.approx(2 / 4)
    assert sc["search_mrr@10"] == pytest.approx(0.5)


def tiny_pool(n=10, groups=None):
    keys = [f"k{i}" for i in range(n)]
    g = groups or {k: k for k in keys}
    return R.Pool(keys, np.array(["v"] * n), np.arange(n) * 6.0, np.arange(n) * 6.0 + 8, np.arange(n),
                  np.ones(n, dtype=bool), [""] * n, {"gated": g, "all": g}, np.eye(n))


def test_random_baseline_matches_the_formula():
    # one correct event among 10, no collapse: P(rank <= k) = k / 10
    pool = tiny_pool()
    lab = R.Label("e", "v", 0.0, 8.0, "s", "judge", True, "k0")
    rb = R.random_baseline(pool, {"e": lab}, scope="video", window_set="gated", collapse=False, ks=[1, 5],
                           mrr_k=10, shuffles=20000, seed=0, min_overlap_s=1.0)
    assert rb["strict_search_r@1"] == pytest.approx(0.1, abs=0.01)
    assert rb["strict_search_r@5"] == pytest.approx(0.5, abs=0.015)
    # MRR@10 for one target among 10 = mean of 1/r over r = 1..10
    assert rb["strict_search_mrr@10"] == pytest.approx(np.mean(1 / np.arange(1, 11)), abs=0.01)


def test_random_baseline_with_collapse_counts_groups():
    # 10 events in 2 groups of 5; the correct caption k0 is in group A. With collapse there are 2 results,
    # and group A shows k0 with probability 1/5: strict r@5 = 0.2.
    groups = {f"k{i}": ("A" if i < 5 else "B") for i in range(10)}
    pool = tiny_pool(groups=groups)
    lab = R.Label("e", "v", 0.0, 8.0, "s", "judge", True, "k0")
    rb = R.random_baseline(pool, {"e": lab}, scope="video", window_set="gated", collapse=True, ks=[1, 5],
                           mrr_k=10, shuffles=20000, seed=0, min_overlap_s=1.0)
    assert rb["strict_search_r@5"] == pytest.approx(0.2, abs=0.015)
    assert rb["strict_search_r@1"] == pytest.approx(0.1, abs=0.01)  # group A first (1/2) x shows k0 (1/5)


def test_joined_random_is_one_in_n_windows():
    pool = tiny_pool()
    lab = R.Label("e", "v", 0.0, 8.0, "s", "judge", True, "k0")
    assert R.joined_random(pool, {"e": lab}, scope="video", ks=[1, 5]) == {
        "group_search_r@1": pytest.approx(0.1), "group_search_r@5": pytest.approx(0.5)}


def test_bootstrap_tie_and_difference():
    a = [R.Outcome(f"e{i}", f"v{i % 4}", True, 1, 1, 1, ()) for i in range(8)]
    b = [R.Outcome(f"e{i}", f"v{i % 4}", True, None, None, None, ()) for i in range(8)]
    r = R.boot(a, b, "group", 5, "search", 200, 0)
    assert r["diff"] == 1.0 and not r["tie"]
    same = R.boot(a, a, "group", 5, "search", 200, 0)
    assert same["diff"] == 0.0 and same["tie"]


def test_experiment_text_templates_match_the_index_text():
    from anveshan.eval.retrieval_experiments import doc_text
    from anveshan.index.build import embedded_text

    r = {"who": " a man ", "action": "runs ", "place": "on the road", "objects": ["bag", "hat"], "scene": " a street "}
    assert doc_text("{who} {action}, {where}", r) == embedded_text("{who} {action}, {where}", " a man ", "runs ",
                                                                   "on the road")
    assert doc_text("{who} {action}, {where}. Objects: {objects}. Scene: {scene}", r) == \
        "a man runs, on the road. Objects: bag, hat. Scene: a street"
    assert doc_text("{objects}", {**r, "objects": []}) == "none"
