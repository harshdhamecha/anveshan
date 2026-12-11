"""Sweep expansion, threshold resolution and setting identity (anveshan.eval.gate_sweep)."""

import polars as pl
import pytest

from anveshan.config import ROOT, GateSettings
from anveshan.eval import gate_sweep as gs

DEFAULT = GateSettings()  # mode motion_and_detector, diff_frac_p90 > 0.005, pv classes, c0.4 f2, hb on

SWEEP = {
    "class_sets": {"pv": ["person", "car"], "pva": ["person", "car", "dog"]},
    "blocks": [
        {"mode": "none"},
        {"mode": "motion", "signal": ["diff_frac_p90"], "quantile": [25, 50], "heartbeat": [False, True]},
        {"mode": "detector", "min_conf": [0.3, 0.4], "min_frames": [2], "classes": ["pv"],
         "heartbeat": [False]},
        {"mode": "motion_and_detector", "signal": ["diff_frac_p90"], "quantile": [25],
         "detector": [{"min_conf": 0.4, "min_frames": 2, "classes": "pva"}], "heartbeat": [True]},
    ],
    "include_default": True,
}


def test_expand_counts_ids_and_default_last():
    specs = gs.expand_sweep(SWEEP, DEFAULT)
    ids = [s.setting_id for s in specs]
    assert ids == ["none", "mot_dfp90_q25_hb0", "mot_dfp90_q25_hb1", "mot_dfp90_q50_hb0",
                   "mot_dfp90_q50_hb1", "det_c0.3_f2_pv_hb0", "det_c0.4_f2_pv_hb0",
                   "md_dfp90_q25_c0.4_f2_pva_hb1", "default"]
    assert specs[-1].threshold == 0.005 and specs[-1].quantile is None


def test_duplicate_settings_rejected():
    bad = {"blocks": [{"mode": "none"}, {"mode": "none"}]}
    with pytest.raises(ValueError, match="duplicate"):
        gs.expand_sweep(bad, DEFAULT)


def test_unknown_keys_and_class_sets_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        gs.expand_sweep({"blocks": [{"mode": "motion", "treshold": 1}]}, DEFAULT)
    with pytest.raises(ValueError, match="unknown class set"):
        gs.expand_sweep({"blocks": [{"mode": "detector", "min_conf": 0.4, "min_frames": 1,
                                     "classes": "nope"}]}, DEFAULT)


def test_quantile_thresholds_resolve_from_windows():
    specs = gs.expand_sweep(SWEEP, DEFAULT)
    w = pl.DataFrame({"diff_frac_p90": [0.0, 1.0, 2.0, 3.0, 4.0, None]})
    th = gs.resolve_thresholds(w, specs)
    assert th[("diff_frac_p90", 25.0)] == pytest.approx(1.0)  # nulls dropped, linear interpolation
    assert th[("diff_frac_p90", 50.0)] == pytest.approx(2.0)
    g = gs.resolve(next(s for s in specs if s.setting_id == "mot_dfp90_q50_hb1"), th, DEFAULT)
    assert g.mode == "motion" and g.motion.threshold == pytest.approx(2.0) and g.heartbeat


def test_non_detector_settings_use_default_table_conf():
    specs = {s.setting_id: s for s in gs.expand_sweep(SWEEP, DEFAULT)}
    assert gs.table_min_conf(specs["none"], DEFAULT) == DEFAULT.detector.min_conf
    assert gs.table_min_conf(specs["det_c0.3_f2_pv_hb0"], DEFAULT) == 0.3


def test_default_setting_resolves_to_config_gate():
    specs = gs.expand_sweep(SWEEP, DEFAULT)
    g = gs.resolve(specs[-1], {}, DEFAULT)
    assert gs.effective_params(g) == gs.effective_params(DEFAULT)


def test_effective_params_ignore_unused_fields():
    a = GateSettings(mode="motion", motion={"signal": "diff_frac_p90", "threshold": 0.01},
                     detector={"min_conf": 0.3})
    b = GateSettings(mode="motion", motion={"signal": "diff_frac_p90", "threshold": 0.01},
                     detector={"min_conf": 0.5})
    assert gs.param_hash(a) == gs.param_hash(b)
    assert gs.param_hash(GateSettings(mode="none")) == gs.param_hash(GateSettings(mode="none", heartbeat=False))


def test_repo_sweep_v1_has_58_settings():
    sweep, _ = gs.load_sweep(ROOT / "configs" / "sweeps" / "gate_v1.yaml")
    specs = gs.expand_sweep(sweep, DEFAULT)
    assert len(specs) == 58
    assert len({s.setting_id for s in specs}) == 58
