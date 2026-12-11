"""Hand-worked cases for the gate-evaluation metrics (anveshan.eval.gate_metrics)."""

import numpy as np
import polars as pl
import pytest

from anveshan.config import GateSettings
from anveshan.eval import gate_metrics as gm
from anveshan.ingest.gate import select_windows
from anveshan.ingest.windows import make_grid

TAU, TOL = 0.5, 0.05


def events(*spans, video="v"):
    return pl.DataFrame({
        "video_id": [video] * len(spans), "category": ["C"] * len(spans),
        "start": [float(s) for s, _ in spans], "end": [float(e) for _, e in spans],
        "duration": [float(e - s) for s, e in spans],
    })


def kept(*spans, video="v"):
    return pl.DataFrame({"video_id": [video] * len(spans),
                         "start": [float(s) for s, _ in spans], "end": [float(e) for _, e in spans]},
                        schema={"video_id": pl.String, "start": pl.Float64, "end": pl.Float64})


def cov_of(ev_span, *kept_spans):
    return gm.coverage_table(events(ev_span), kept(*kept_spans)).row(0, named=True)


# ---------------------------------------------------------------- union and coverage


def test_union_merges_overlaps_and_sorts():
    u = gm.union_intervals([6, 0, 20], [14, 8, 28])
    assert u.tolist() == [[0, 14], [20, 28]]


def test_event_inside_one_kept_window():
    r = cov_of((2, 5), (0, 8))
    assert r["covered"] == pytest.approx(3) and r["coverage"] == pytest.approx(1)


def test_event_spanning_two_overlapping_kept_windows_not_double_counted():
    # windows [0,8] and [6,14] overlap on [6,8]; event [4,12] is fully covered: 8 s, not 10 s
    r = cov_of((4, 12), (0, 8), (6, 14))
    assert r["covered"] == pytest.approx(8) and r["coverage"] == pytest.approx(1)


def test_event_spanning_kept_and_dropped_window_is_partial():
    # only [0,8] kept; [6,14] dropped. Event [6,12]: covered [6,8] = 2 of 6 s
    r = cov_of((6, 12), (0, 8))
    assert r["covered"] == pytest.approx(2) and r["coverage"] == pytest.approx(1 / 3)


def test_event_in_gap_between_kept_windows_is_lost():
    r = cov_of((9, 11), (0, 8), (12, 20))
    assert r["covered"] == 0 and r["coverage"] == 0


def test_no_kept_windows_all_lost():
    out = gm.coverage_table(events((0, 4), (5, 9)), kept())
    assert out["covered"].to_list() == [0, 0]
    st = gm.recall_stats(out["covered"], out["duration"], TAU, TOL)
    assert st["recall"] == 0 and st["lost_rate"] == 1


def test_windows_of_other_videos_do_not_cover():
    out = gm.coverage_table(events((0, 4), video="a"), kept((0, 8), video="b"))
    assert out["covered"][0] == 0


# Clipping to the video end happens when events are built (uca.build_events, tested in
# test_uca.py); here: an event past the last window is covered only up to the window end.
def test_event_past_last_window_partially_covered():
    r = cov_of((18, 22), (12, 20))
    assert r["covered"] == pytest.approx(2) and r["coverage"] == pytest.approx(0.5)


# ---------------------------------------------------------------- recall thresholds


def test_recall_boundary_exactly_tau_counts():
    st = gm.recall_stats([1.0], [2.0], TAU, TOL)  # coverage exactly 0.5
    assert st["recall"] == 1


def test_recall_just_below_tau_does_not_count():
    st = gm.recall_stats([0.999], [2.0], TAU, TOL)
    assert st["recall"] == 0 and st["recall_any"] == 1 and st["lost_rate"] == 0


def test_recall_any_and_full_with_tolerance():
    covered = [0.0, 0.1, 4.97, 4.9]  # durations 5: lost, tiny, full within 0.05 s, not full
    st = gm.recall_stats(covered, [5.0] * 4, TAU, TOL)
    assert st["recall_any"] == pytest.approx(3 / 4)
    assert st["recall_full"] == pytest.approx(1 / 4)
    assert st["recall"] == pytest.approx(2 / 4)
    assert st["lost_rate"] == pytest.approx(1 / 4)


def test_macro_recall_averages_categories():
    df = pl.DataFrame({"category": ["A", "A", "A", "B"], "coverage": [1.0, 1.0, 1.0, 0.0]})
    # micro would be 0.75; macro = mean(1.0, 0.0)
    assert gm.macro_recall(df, TAU) == pytest.approx(0.5)


# ---------------------------------------------------------------- cost


def test_skip_rate_pooled_differs_from_mean_of_per_video():
    # video a: 1 of 10 kept (skip 0.9), video b: 1 of 2 kept (skip 0.5)
    pooled = gm.skip_rate(1 + 1, 10 + 2)
    per_video = np.mean([gm.skip_rate(1, 10), gm.skip_rate(1, 2)])
    assert pooled == pytest.approx(10 / 12)
    assert per_video == pytest.approx(0.7)


def test_skip_rate_empty_is_none():
    assert gm.skip_rate(0, 0) is None


def test_kept_seconds_counts_overlap():
    # [0,8] and [6,14] kept: 16 s of video processed even though the union is 14 s
    assert gm.kept_seconds([0, 6, 12], [8, 14, 20], [True, True, False]) == pytest.approx(16)


# ---------------------------------------------------------------- best at target


def table(rows):
    return pl.DataFrame(rows, schema=["grid", "detector_model", "setting_id", "mode", "recall", "skip_rate"],
                        orient="row")


def test_best_at_target_picks_highest_skip_meeting_target():
    t = table([("8/6", "m", "a", "motion", 0.99, 0.30),
               ("8/6", "m", "b", "detector", 0.97, 0.60),
               ("8/6", "m", "c", "motion", 0.90, 0.90)])
    b = gm.best_at_target(t, [0.95, 0.99])
    assert b.filter(pl.col("target") == 0.95)["setting_id"][0] == "b"
    assert b.filter(pl.col("target") == 0.99)["setting_id"][0] == "a"


def test_best_at_target_ties_higher_recall_then_simpler_mode():
    t = table([("8/6", "m", "x", "detector", 0.96, 0.5),
               ("8/6", "m", "y", "motion", 0.98, 0.5),      # same skip, higher recall
               ("8/6", "m", "z", "motion_and_detector", 0.98, 0.5)])  # same skip+recall, less simple
    assert gm.best_at_target(t, [0.95])["setting_id"][0] == "y"
    t2 = table([("8/6", "m", "z", "motion_and_detector", 0.98, 0.5),
                ("8/6", "m", "y", "detector", 0.98, 0.5)])
    assert gm.best_at_target(t2, [0.95])["setting_id"][0] == "y"


def test_best_at_target_reports_when_nothing_qualifies():
    t = table([("8/6", "m", "a", "motion", 0.90, 0.3)])
    b = gm.best_at_target(t, [0.95])
    assert b["setting_id"][0] is None and "no setting reaches 0.95" in b["note"][0]


def test_best_at_target_is_per_variant():
    t = table([("8/6", "m", "a", "motion", 0.99, 0.3), ("4/3", "m", "b", "motion", 0.99, 0.6)])
    b = gm.best_at_target(t, [0.95])
    assert dict(zip(b["grid"], b["setting_id"])) == {"8/6": "a", "4/3": "b"}


# ---------------------------------------------------------------- grid ceiling


def test_mode_none_on_full_grid_gives_recall_one():
    duration = 60.0
    grid = make_grid(duration, 8.0, 6.0, 2.0)
    windows = pl.DataFrame({
        "video_id": ["v"] * len(grid), "window_idx": list(range(len(grid))),
        "start": [s for s, _ in grid], "end": [e for _, e in grid],
        "is_heartbeat": [False] * len(grid),
    })
    sel = select_windows(windows, GateSettings(mode="none"))
    ev = events((0, 1), (7.5, 8.5), (30, 59.9), (58, 60))
    cov = gm.coverage_table(ev, sel.filter("keep"))
    st = gm.recall_stats(cov["covered"], cov["duration"], TAU, TOL)
    assert st["recall"] == 1 and st["recall_full"] == 1


# ---------------------------------------------------------------- helpers


def test_best_overlap_window_and_no_overlap():
    assert gm.best_overlap_window(5, 9, [0, 6], [8, 14]) == 0  # tie: [5,8]=3 s, [6,9]=3 s -> earliest
    assert gm.best_overlap_window(5, 10, [0, 6], [8, 14]) == 1  # [6,10]=4 beats [5,8]=3
    assert gm.best_overlap_window(30, 31, [0, 6], [8, 14]) is None


def test_duration_buckets_edges():
    edges = [2, 8]
    assert [gm.duration_bucket(d, edges) for d in (1.9, 2.0, 8.0, 8.1)] == ["<2s", "2-8s", "2-8s", ">8s"]
    assert gm.duration_bucket_labels(edges) == ["<2s", "2-8s", ">8s"]
