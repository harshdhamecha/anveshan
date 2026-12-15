"""Stage 3c (anveshan.eval.gate_impact): shortlist rules, gate config round trip, gated items, cost, bootstrap."""

import polars as pl
import pytest

from anveshan.config import GateImpactGate, GateSettings
from anveshan.eval import gate_impact as gi
from anveshan.eval.caption_metrics import event_item, to_judge_item
from anveshan.eval.caption_stats import paired_bootstrap
from anveshan.eval.gate_sweep import param_hash
from anveshan.ingest.gate import select_windows

DEFAULT = GateSettings()


def _settings(rows):
    return pl.DataFrame(rows, schema=["setting_id", "mode", "heartbeat", "skip_rate", "recall@0.5", "best_for"],
                        orient="row")


ST1B = _settings([
    ("none", "none", None, 0.00, 1.00, ""),
    ("det_c0.3_f2_pv_hb0", "detector", False, 0.08, 0.98, ""),
    ("det_c0.3_f2_pv_hb1", "detector", True, 0.06, 0.98, ""),
    ("mot_dfp90_q10_hb0", "motion", False, 0.11, 0.99, "0.95;0.98"),
    ("mot_dfp90_q50_hb0", "motion", False, 0.50, 0.70, ""),
    ("mot_dfp90_q50_hb1", "motion", True, 0.40, 0.80, ""),
    ("md_dfp90_q25_c0.4_f2_pv_hb1", "motion_and_detector", True, 0.22, 0.93, ""),
    ("md_dfp90_q25_c0.4_f2_pv_hb0", "motion_and_detector", False, 0.27, 0.90, ""),
    ("default", "motion_and_detector", True, 0.32, 0.87, ""),
])


def test_pareto_front_drops_dominated_settings():
    ids = gi.pareto_front(ST1B)["setting_id"].to_list()
    # detectors: q10 skips more AND covers more; everything else trades skip for coverage
    assert "det_c0.3_f2_pv_hb0" not in ids and "det_c0.3_f2_pv_hb1" not in ids
    assert ids == ["none", "mot_dfp90_q10_hb0", "md_dfp90_q25_c0.4_f2_pv_hb1", "md_dfp90_q25_c0.4_f2_pv_hb0",
                   "default", "mot_dfp90_q50_hb1", "mot_dfp90_q50_hb0"]


def test_hb_partner():
    assert gi.hb_partner("mot_dfp90_q50_hb1") == "mot_dfp90_q50_hb0"
    assert gi.hb_partner("det_c0.3_f2_pv_hb0") == "det_c0.3_f2_pv_hb1"
    assert gi.hb_partner("default") is None and gi.hb_partner("none") is None


def test_shortlist_has_references_targets_and_every_mode_heartbeat_pair():
    out = gi.propose_shortlist(ST1B, [0.1, 0.4])
    why = {d["setting_id"]: " | ".join(d["reasons"]) for d in out}
    assert "dense reference" in why["none"] and "default.yaml" in why["default"]
    assert "best at coverage target" in why["mot_dfp90_q10_hb0"] and "nearest to 10%" in why["mot_dfp90_q10_hb0"]
    assert "nearest to 40%" in why["mot_dfp90_q50_hb1"]
    # motion hb0/hb1 and md hb1 are covered; md hb0 -> partner of a listed md setting? default has no partner,
    # so md hb0 falls back to its own best setting; detector hb0 -> best, then hb1 -> its partner
    assert "best setting" in why["md_dfp90_q25_c0.4_f2_pv_hb0"]
    assert "best setting" in why["det_c0.3_f2_pv_hb0"]
    assert "partner of det_c0.3_f2_pv_hb0" in why["det_c0.3_f2_pv_hb1"]
    skips = [ST1B.filter(pl.col("setting_id") == d["setting_id"])["skip_rate"][0] for d in out]
    assert skips == sorted(skips)


@pytest.mark.parametrize("g", [
    GateSettings(mode="none", heartbeat=False),
    DEFAULT,
    DEFAULT.model_copy(update={"mode": "motion", "heartbeat": False}),
    GateSettings.model_validate({**DEFAULT.model_dump(), "mode": "detector",
                                 "detector": {"classes": ["person", "dog"], "min_frames": 1, "min_conf": 0.3}}),
])
def test_config_entry_round_trip_keeps_param_hash(g):
    e = gi.gate_entry("x", g)
    assert param_hash(gi.to_gate(e, DEFAULT)) == param_hash(g)


def test_entry_requires_its_mode_parameters():
    with pytest.raises(ValueError, match="needs signal and threshold"):
        GateImpactGate(id="m", mode="motion")
    with pytest.raises(ValueError, match="needs min_conf"):
        GateImpactGate(id="d", mode="detector", min_conf=0.4)


# ---------------------------------------------------------------- Parts B-E (the five tests from the prompt)

CLASS_STATS = pl.List(pl.Struct({"class_name": pl.String, "n_frames": pl.Int64}))


def _stage1_windows():
    return pl.DataFrame({
        "video_id": ["v"] * 4, "window_idx": [0, 1, 2, 3],
        "diff_frac_p90": [0.0, 0.01, 0.002, None], "is_heartbeat": [True, False, False, False],
        "obj_min_conf": [0.4] * 4,
        "class_stats": [[{"class_name": "person", "n_frames": 3}], [], [{"class_name": "car", "n_frames": 1}], []],
    }, schema_overrides={"class_stats": CLASS_STATS, "window_idx": pl.Int32})


def test_gating_keeps_a_subset_matching_select_windows():
    w = _stage1_windows()
    e = GateImpactGate(id="m", mode="motion", heartbeat=True, signal="diff_frac_p90", threshold=0.005)
    g = gi.to_gate(e, DEFAULT)
    kept = gi.kept_keys(w, g)
    ref = select_windows(w, g)
    assert kept == {(r["video_id"], r["window_idx"]) for r in ref.filter("keep").iter_rows(named=True)}
    assert kept <= set(w.select("video_id", "window_idx").iter_rows())
    assert kept == {("v", 0), ("v", 1)}  # 0: heartbeat only, 1: motion; 2 below threshold, 3 null motion
    assert gi.kept_keys(w, GateSettings(mode="none", heartbeat=False)) == set(w.select("video_id", "window_idx").iter_rows())


def _caption_windows():
    ev = lambda a: {"who": "a man", "action": a, "objects": [], "where": "street", "phase": "early"}
    return [{"window_idx": 0, "start": 0.0, "end": 8.0, "status": "ok", "scene": "a street", "events": [ev("walks")]},
            {"window_idx": 1, "start": 6.0, "end": 14.0, "status": "ok", "scene": "a street", "events": [ev("runs")]},
            {"window_idx": 2, "start": 12.0, "end": 20.0, "status": "ok", "scene": "a street", "events": []}]


EVENT = {"event_id": "v#0", "video_id": "v", "start": 5.0, "end": 13.0, "sentence": "A man runs."}


def test_all_windows_skipped_is_gated_out_and_counts_as_not_described():
    it = gi.gated_item(EVENT, _caption_windows(), set(), 1.0, "qwen", "g")
    assert it["status"] == "gated_out" and it["n_windows"] == 0 and it["n_windows_dense"] == 3
    assert gi.in_denominator(it["status"]) and not gi.counts_as_described(it["status"], None)
    # a real grid ceiling (no window overlaps even dense) stays `no_window`, excluded as in 3b
    far = {**EVENT, "start": 100.0, "end": 101.0}
    it2 = gi.gated_item(far, _caption_windows(), set(), 1.0, "qwen", "g")
    assert it2["status"] == "no_window" and not gi.in_denominator(it2["status"])
    # recall over [gated_out, judged yes] = 1/2: the gated-out event stays in the denominator
    rows = [("gated_out", None), ("judge", True)]
    den = [r for r in rows if gi.in_denominator(r[0])]
    assert sum(gi.counts_as_described(*r) for r in den) / len(den) == 0.5


def test_all_windows_kept_gives_byte_identical_judge_input():
    ws = _caption_windows()
    dense = {**event_item(EVENT, ws, 1.0, "qwen"), "sentence": EVENT["sentence"], "start": EVENT["start"],
             "end": EVENT["end"]}
    full = gi.gated_item(EVENT, ws, {0, 1, 2}, 1.0, "qwen", "g")
    assert full["captions"] == dense["captions"]
    assert to_judge_item(full).content() == to_judge_item(dense).content()  # the judge cache key hashes this
    part = gi.gated_item(EVENT, ws, {0, 2}, 1.0, "qwen", "g")
    assert part["status"] == "judge" and part["captions"] != dense["captions"] and part["n_windows"] == 2


def test_gemini_cost_under_a_gate_is_the_sum_over_kept_windows():
    w = pl.DataFrame({"video_id": ["v"] * 3, "window_idx": [0, 1, 2], "prompt_tokens": [1000, 2000, 4000],
                      "output_tokens": [100, 200, 400], "thinking_tokens": [10, None, 40]},
                     schema_overrides={"window_idx": pl.Int32})
    price = {"input": 1.5, "output": 7.5}
    c = gi.gemini_cost(gi.keep_filter(w, {("v", 0), ("v", 2)}), price, footage_h=2.0)
    expect = ((1000 + 4000) * 1.5 + (100 + 10 + 400 + 40) * 7.5) / 1e6
    assert c["cost_usd"] == pytest.approx(expect)
    assert c["per_camera_day"] == pytest.approx(expect / 2.0 * 24)  # divided by ALL footage, not kept footage
    assert gi.gemini_cost(gi.keep_filter(w, set()), price, 2.0)["cost_usd"] == 0


def test_bootstrap_pairs_gated_and_dense_on_the_same_videos():
    vids = [f"v{i}" for i in range(6)]
    calls = []

    def stat(key, vl):
        calls.append((key, tuple(vl)))
        return float(len(vl))

    out = paired_bootstrap(vids, stat, 25, 7, models=("g|qwen", "none|qwen"))
    assert len(calls) == 2 * 26  # the point estimate + 25 resamples, two calls each
    for a, b in zip(calls[::2], calls[1::2]):
        assert a[0] == "g|qwen" and b[0] == "none|qwen" and a[1] == b[1]
    assert out["diff"] == 0 and out["valid_resamples"] == 25


def test_pareto_mask_cheaper_and_better():
    # cost, value: (10, .5) is dominated by (8, .6); (8, .6) and (5, .4) trade off
    assert gi.pareto_mask([10, 8, 5], [0.5, 0.6, 0.4]) == [False, True, True]
    assert gi.pareto_mask([10, 8], [0.7, 0.7]) == [False, True]  # same value, cheaper wins


def test_busy_windows_use_the_overlap_rule():
    w = pl.DataFrame({"video_id": ["v"] * 3, "window_idx": [0, 1, 2], "start": [0.0, 6.0, 12.0],
                      "end": [8.0, 14.0, 20.0]})
    ev = pl.DataFrame({"video_id": ["v"], "start": [7.5], "end": [9.0]})  # 0.5 s into w0, 1.5 s into w1
    assert gi.busy_windows(ev, w, 1.0) == {("v", 1)}


def test_still_keep_rate_is_the_heartbeat_share_for_motion_gates():
    motion = GateSettings(mode="motion", heartbeat=True, heartbeat_s=30.0)
    assert gi.still_keep_rate(motion, 6.0) == pytest.approx(0.2)  # 1 window in 5
    assert gi.still_keep_rate(motion.model_copy(update={"heartbeat": False}), 6.0) == 0.0
    assert gi.still_keep_rate(DEFAULT, 6.0) == pytest.approx(0.2)  # motion_and_detector needs motion too
    assert gi.still_keep_rate(GateSettings(mode="detector"), 6.0) is None
    assert gi.still_keep_rate(GateSettings(mode="none", heartbeat=False), 6.0) == 1.0


def test_project_per_day_weights_busy_and_quiet_windows():
    # 1000 windows/day, 10% busy: 100 busy x 0.5 kept x $2 + 900 quiet x 0.1 kept x $1 = 100 + 90
    assert gi.project_per_day(1000, 0.1, 0.5, 0.1, 2.0, 1.0) == pytest.approx(190.0)
    assert gi.project_per_day(1000, 0.1, 1.0, 1.0, 1.0, 1.0) == pytest.approx(1000.0)  # dense, flat price
