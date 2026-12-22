"""Stage 5a Part G metric functions on hand-worked examples."""

import polars as pl
import pytest

from anveshan.eval.tool_eval import (
    Item,
    auroc,
    build_items,
    chunks,
    cluster_ci,
    combine,
    false_yes_added,
    merge_chunks,
    rescue_rate,
    threshold_at_precision,
)


def test_auroc():
    # pairs: (0.9>0.2), (0.9>0.5), (0.5=0.5 -> half), (0.5>0.2): 3.5 / 4
    assert auroc([0.9, 0.5], [0.2, 0.5]) == pytest.approx(0.875)
    assert auroc([1.0], [0.0]) == 1.0
    assert auroc([0.0], [1.0]) == 0.0


def test_threshold_at_precision():
    pos, neg = [0.9, 0.8, 0.6, 0.3], [0.7, 0.2]
    # t=0.8: 2/2; t=0.7: 2/3 (fails); t=0.6: 3/4; t=0.3: 4/5 -> precision is not monotonic in t, and the
    # lowest threshold that still reaches 0.75 is 0.3 (all positives kept)
    assert threshold_at_precision(pos, neg, 0.75) == {"threshold": 0.3, "precision": 0.8, "recall": 1.0}
    assert threshold_at_precision(pos, neg, 0.9)["threshold"] == 0.8
    assert threshold_at_precision([0.1], [0.9], 0.9) is None


def test_rescue_and_false_yes():
    a = ["no", "unclear", "yes", "no"]
    b = ["yes", "no", "no", "yes"]
    assert rescue_rate(a, b) == (2, 3)  # A not yes at 0, 1, 3; B yes at 0 and 3
    assert false_yes_added(a, b) == (2, 2)  # A no at 0, 3; B yes at both


def test_combine_and_merge():
    assert combine("no", "unclear", "zoom-first") == "no"
    assert combine("no", "yes", "zoom-first") == "yes"
    assert combine("yes", "unclear", "and") == "unclear"
    assert combine("unclear", "no", "or") == "no"
    assert merge_chunks(["no", "yes"]) == "yes"
    assert merge_chunks(["unclear", "no"]) == "no"
    assert merge_chunks(["unclear", "unclear"]) == "unclear"
    assert chunks(0.0, 40.0, 16.0) == [(0.0, 40 / 3), (40 / 3, 80 / 3), (80 / 3, 40.0)]
    assert chunks(5.0, 9.0, 16.0) == [(5.0, 9.0)]


def test_cluster_ci_resamples_videos():
    m, lo, hi = cluster_ci([1, 1, 0, 0], ["a", "a", "b", "b"], 500, 0)
    assert m == 0.5 and lo == 0.0 and hi == 1.0  # two videos: all-a, all-b or mixed
    m, lo, hi = cluster_ci([1, 1, 1], ["a", "b", "c"], 200, 0)
    assert (m, lo, hi) == (1.0, 1.0, 1.0)


def test_build_items_negatives():
    ev = pl.DataFrame({"event_id": ["v1#0", "v2#0"], "video_id": ["v1", "v2"], "category": ["Abuse", "Arson"],
                       "start": [10.0, 3.0], "end": [14.0, 5.0], "sentence": ["A man runs.", "A car burns."]})
    items = build_items(ev, {"v1": 60.0, "v2": 8.0}, seed=1, min_gap=2.0)
    by = {i.item_id: i for i in items}
    neg = by["v1#0|neg_same"]
    assert neg.end - neg.start == 4.0 and (neg.end <= 8.0 or neg.start >= 16.0)
    assert "v2#0|neg_same" not in by  # 8 s video: no 2 s span keeps 2 s away from 3-5 s
    other = by["v1#0|neg_other"]
    assert (other.start, other.end, other.video_id, other.sentence) == (10.0, 14.0, "v1", "A car burns.")
    assert Item("x", "positive", "e", "v", 0, 1, "A man runs.").question == "Does the following happen: A man runs?"
