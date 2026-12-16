"""Stage 1c: track-activity signals (anveshan.ingest.track_activity) and the `track` gate mode."""

import numpy as np
import polars as pl
import pytest

from anveshan.config import GateSettings
from anveshan.eval import gate_sweep as gs
from anveshan.ingest.gate import select_windows
from anveshan.ingest.track_activity import (
    attach_track_activity,
    box_signals,
    video_track_signals,
)


def _walk(n=40, w=20.0, h=40.0, dx=0.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    x = np.arange(n) * dx + rng.uniform(-jitter, jitter, n)
    y = rng.uniform(-jitter, jitter, n)
    return x, y, x + w, y + h


def test_signals_are_scale_invariant():
    a = box_signals(*_walk(w=20, h=40, dx=1.0))
    b = box_signals(*(2 * v for v in _walk(w=20, h=40, dx=1.0)))  # same motion, boxes twice as big
    assert a["travel"] == pytest.approx(b["travel"]) and a["shape"] == pytest.approx(b["shape"])
    assert b["size"] == pytest.approx(2 * a["size"])


def test_one_pixel_jitter_stays_below_the_lowest_thresholds():
    s = box_signals(*_walk(w=20, h=40, jitter=1.0))  # small box, +-1 px on every edge
    assert s["travel"] < 0.25 and s["shape"] < 0.3


def test_one_outlier_box_does_not_trigger_travel():
    x1, y1, x2, y2 = _walk(w=30, h=60)
    x1[17] += 90  # tracker glitch: one box 3 body widths away
    x2[17] += 90
    assert box_signals(x1, y1, x2, y2)["travel"] < 0.1  # p90 over 40 boxes ignores it (the max would be ~2)


def test_walking_is_travel():
    assert box_signals(*_walk(w=30, h=60, dx=3.0))["travel"] > 1.0  # 120 px in 8 s = 2.8 sizes from the middle


def _write_video(tmp_path, dets, frames_t):
    pl.DataFrame({"frame_idx": list(range(len(frames_t))), "t": frames_t}).write_parquet(tmp_path / "frames.parquet")
    d = pl.DataFrame(dets).with_columns(pl.col("track_id").cast(pl.Int32))
    d.write_parquet(tmp_path / "detections.parquet")
    tr = (d.group_by("track_id").agg(pl.col("class_name").first(), pl.col("t").min().alias("first_t"),
                                     pl.col("t").max().alias("last_t"), pl.len().alias("n_frames"),
                                     pl.col("conf").mean().alias("mean_conf")))
    tr.write_parquet(tmp_path / "tracks.parquet")


def test_entry_exit_not_at_video_edges(tmp_path):
    t = [round(0.2 * i, 1) for i in range(100)]  # 20 s at 5 fps
    rows = []
    for ti in t:  # track 1: in view from the first frame to 10 s (exits at 10 s); track 2: enters at 12 s, to the end
        if ti <= 10.0:
            rows.append({"t": ti, "track_id": 1, "class_name": "person", "conf": 0.9, "x1": 0.0, "y1": 0.0, "x2": 10.0, "y2": 20.0})
        if ti >= 12.0:
            rows.append({"t": ti, "track_id": 2, "class_name": "car", "conf": 0.9, "x1": 50.0, "y1": 0.0, "x2": 90.0, "y2": 20.0})
    _write_video(tmp_path, rows, t)
    win = pl.DataFrame({"video_id": ["v"] * 3, "window_idx": [0, 1, 2], "start": [0.0, 6.0, 12.0], "end": [8.0, 14.0, 19.8]},
                       schema_overrides={"window_idx": pl.Int32})
    sig = video_track_signals(tmp_path, win, 0.3)
    get = lambda w, k: sig.filter((pl.col("window_idx") == w) & (pl.col("track_id") == k)).row(0, named=True)
    assert not get(0, 1)["entry"]  # present at the video's first frame: not an entry
    assert get(1, 1)["exit"] and not get(1, 1)["entry"]
    assert get(1, 2)["entry"] and get(2, 2)["entry"]  # the 12.0 s frame belongs to both windows
    assert not get(2, 2)["exit"]  # still in view at the video's last frame: not an exit


def _table(acts, min_conf=0.3, heartbeat=(False,)):
    n = len(acts)
    w = pl.DataFrame({"video_id": ["v"] * n, "window_idx": list(range(n)), "start": [6.0 * i for i in range(n)],
                      "end": [6.0 * i + 8 for i in range(n)], "is_heartbeat": list(heartbeat) * n if len(heartbeat) == 1 else list(heartbeat),
                      "obj_min_conf": [min_conf] * n}, schema_overrides={"window_idx": pl.Int32})
    rows = [{"video_id": "v", "window_idx": i, "track_id": 1, "class_name": "person", "track_mean_conf": 0.8,
             "n_boxes": 40, "n_obs": a.get("n_obs", 40), "size": a.get("size", 40.0), "width": 20.0, "height": 80.0,
             "travel": a.get("travel", 0.0), "travel_w": 0.0, "shape": a.get("shape", 0.0),
             "entry": a.get("entry", False), "exit": False, "track_s": a.get("track_s", 30.0)}
            for i, a in enumerate(acts) if a is not None]
    from anveshan.ingest.track_activity import SIGNAL_SCHEMA
    return attach_track_activity(w, pl.DataFrame(rows, schema=SIGNAL_SCHEMA), min_conf)


def _gate(**kw):
    t = {"classes": ["person"], "min_conf": 0.3, "min_obs": 10, "travel_min": 0.5, "shape_min": None,
         "shape_min_size_px": 0, "entry_min_track_s": None, **kw.pop("track", {})}
    return GateSettings.model_validate({"mode": "track", "heartbeat": kw.pop("heartbeat", False),
                                        "detector": {"min_conf": 0.3}, "track": t, **kw})


def test_track_mode_keep_rules():
    w = _table([{"travel": 0.6}, {"travel": 0.6, "n_obs": 5}, {"travel": 0.1}, None,
                {"travel": 0.1, "entry": True, "track_s": 0.5}, {"travel": 0.1, "entry": True, "track_s": 5.0}])
    keep = lambda g: select_windows(w, g)["keep"].to_list()
    assert keep(_gate()) == [True, False, False, False, False, False]  # too few boxes; no track; entry off
    assert keep(_gate(track={"entry_min_track_s": 1.0})) == [True, False, False, False, False, True]  # short track ignored
    other = _gate(track={"classes": ["car"]})
    assert not any(keep(other))


def test_heartbeat_windows_are_kept():
    w = _table([{"travel": 0.0}, {"travel": 0.0}], heartbeat=(True, False))
    sel = select_windows(w, _gate(heartbeat=True))
    assert sel["keep"].to_list() == [True, False] and sel["keep_reason"].to_list() == ["heartbeat", None]


def test_track_table_min_conf_must_match():
    w = _table([{"travel": 0.6}], min_conf=0.4).with_columns(pl.lit(0.3).alias("obj_min_conf"))  # only the track conf differs
    with pytest.raises(ValueError, match="track activity was built with min_conf"):
        select_windows(w, _gate())


def test_existing_modes_ignore_the_track_column():
    base = _table([{"travel": 0.6}, {"travel": 0.0}]).with_columns(
        pl.Series("diff_frac_p90", [0.01, 0.0]),
        pl.Series("class_stats", [[{"class_name": "person", "max_count": 1, "n_frames": 3}], []],
                  dtype=pl.List(pl.Struct({"class_name": pl.String, "max_count": pl.Int64, "n_frames": pl.Int64}))))
    for mode in ("none", "motion", "detector", "motion_and_detector"):
        g = GateSettings.model_validate({"mode": mode, "heartbeat": False, "detector": {"min_conf": 0.3}})
        a = select_windows(base, g)["keep"].to_list()
        b = select_windows(base.drop("track_activity", "trk_min_conf"), g)["keep"].to_list()
        assert a == b


def test_sweep_expands_track_blocks_with_object_relative_ids():
    sweep = {"class_sets": {"pva": ["person", "car", "dog"]},
             "blocks": [{"mode": "track", "classes": ["pva"], "min_conf": [0.3], "min_obs": [10],
                         "travel_min": [0.25, 1.0], "shape_min": [None], "shape_min_size_px": [0],
                         "entry_min_track_s": [None, 3.0], "heartbeat": [True]}]}
    specs = gs.expand_sweep(sweep, GateSettings())
    assert [s.setting_id for s in specs] == ["trk_t0.25_soff_eoff_o10_c0.3_pva_hb1", "trk_t0.25_soff_e3_o10_c0.3_pva_hb1",
                                             "trk_t1_soff_eoff_o10_c0.3_pva_hb1", "trk_t1_soff_e3_o10_c0.3_pva_hb1"]
    g = gs.resolve(specs[1], {}, GateSettings())
    assert g.mode == "track" and g.track.entry_min_track_s == 3.0 and g.detector.min_conf == 0.3
    assert gs.param_hash(g) != gs.param_hash(gs.resolve(specs[0], {}, GateSettings()))
    with pytest.raises(ValueError, match="mode track needs"):
        gs.expand_sweep({"blocks": [{"mode": "track", "classes": ["pva"]}]}, GateSettings())


def test_config_gate_is_the_chosen_track_gate():
    """Decision 0010: the `gate:` block is the evaluated gate trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1."""
    from anveshan.config import load_settings
    from anveshan.eval.gate_impact import to_gate

    s = load_settings()
    entry = next(e for e in s.eval.gate_impact_track.shortlist if e.id == "trk_t0.25_s0.3_e1_o10_c0.3_pva_hb1")
    chosen = to_gate(entry, s.gate)
    assert s.gate.mode == chosen.mode == "track"
    assert (s.gate.heartbeat, s.gate.heartbeat_s) == (chosen.heartbeat, chosen.heartbeat_s)
    assert s.gate.track == chosen.track


def test_gate_input_passes_other_modes_through():
    from anveshan.ingest.gate import gate_input

    w = pl.DataFrame({"video_id": ["v"], "window_idx": [0]})
    g = GateSettings.model_validate({"mode": "motion_and_detector"})
    assert gate_input(w, g, lambda v: (_ for _ in ()).throw(AssertionError("no file access"))) is w


def test_gate_input_attaches_track_signals_for_the_captioning_path(tmp_path):
    """A stored windows table (no track column) + gate_input gives the same keep decisions as the eval
    path (video_track_signals + attach_track_activity): someone walks in window 1 only."""
    from anveshan.ingest.gate import gate_input

    t = [round(0.2 * i, 1) for i in range(100)]
    x = lambda ti: 10.0 * (min(max(ti, 8.4), 11.6) - 8.4)  # walks 32 px between 8.4 s and 11.6 s, in window 1 only
    rows = [{"t": ti, "track_id": 1, "class_name": "person", "conf": 0.9,
             "x1": 100.0 + x(ti), "y1": 0.0, "x2": 120.0 + x(ti), "y2": 40.0} for ti in t]
    _write_video(tmp_path, rows, t)
    win = pl.DataFrame({"video_id": ["v"] * 3, "window_idx": [0, 1, 2], "start": [0.0, 6.0, 12.0],
                        "end": [8.0, 14.0, 19.8], "is_heartbeat": [False] * 3, "obj_min_conf": [0.3] * 3},
                       schema_overrides={"window_idx": pl.Int32})
    gate = _gate(track={"travel_min": 0.25, "classes": ["person"]})
    via_caption = select_windows(gate_input(win, gate, lambda v: tmp_path), gate)
    via_eval = select_windows(attach_track_activity(win, video_track_signals(tmp_path, win, 0.3), 0.3), gate)
    assert via_caption["keep"].to_list() == via_eval["keep"].to_list()
    assert via_caption["keep"].to_list() == [False, True, False]
