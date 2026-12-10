import polars as pl
import pytest

from anveshan.config import GateSettings
from anveshan.ingest.gate import select_windows
from anveshan.ingest.schemas import CLASS_STAT


def cs(**n_frames):
    return [{"class_name": c, "max_count": 1 if n else 0, "n_frames": n} for c, n in n_frames.items()]


@pytest.fixture
def windows():
    # idx: motion  | objects                       | heartbeat
    #  0   high    | person in 3 frames            | yes
    #  1   high    | dog only (not a gate class)   | no
    #  2   low     | car in 2 frames               | no
    #  3   low     | person in 1 frame (< 2)       | yes
    #  4   null    | truck in 5 frames             | no
    return pl.DataFrame({
        "video_id": ["v"] * 5,
        "window_idx": list(range(5)),
        "diff_frac_p90": [0.05, 0.05, 0.001, 0.001, None],
        "class_stats": [cs(person=3), cs(dog=4, person=0), cs(car=2), cs(person=1), cs(truck=5)],
        "is_heartbeat": [True, False, False, True, False],
        "obj_min_conf": [0.4] * 5,
    }, schema_overrides={"class_stats": pl.List(CLASS_STAT)})


def gate(**kw):
    base = {"heartbeat": False, "motion": {"signal": "diff_frac_p90", "threshold": 0.01}}
    return GateSettings.model_validate({**base, **kw})


def test_none_keeps_everything(windows):
    out = select_windows(windows, gate(mode="none", heartbeat=True))
    assert out["keep"].all()
    assert set(out["keep_reason"]) == {"all"}


def test_motion_mode(windows):
    out = select_windows(windows, gate(mode="motion"))
    assert out["keep"].to_list() == [True, True, False, False, False]  # null never passes
    assert out["keep_reason"].to_list() == ["motion", "motion", None, None, None]


def test_detector_mode(windows):
    out = select_windows(windows, gate(mode="detector"))
    assert out["keep"].to_list() == [True, False, True, False, True]


def test_detector_custom_classes_and_min_frames(windows):
    g = gate(mode="detector", detector={"classes": ["dog"], "min_frames": 4, "min_conf": 0.4})
    assert select_windows(windows, g)["keep"].to_list() == [False, True, False, False, False]


def test_motion_and_detector(windows):
    out = select_windows(windows, gate(mode="motion_and_detector"))
    assert out["keep"].to_list() == [True, False, False, False, False]
    assert out["keep_reason"][0] == "motion+detector"


def test_heartbeat_added(windows):
    out = select_windows(windows, gate(mode="motion_and_detector", heartbeat=True))
    assert out["keep"].to_list() == [True, False, False, True, False]
    # window 0 passes the gate itself, so its reason stays the gate's
    assert out["keep_reason"].to_list() == ["motion+detector", None, None, "heartbeat", None]


def test_input_not_modified(windows):
    before = windows.clone()
    select_windows(windows, gate(mode="detector", heartbeat=True))
    assert windows.equals(before)
    assert "keep" not in windows.columns


def test_min_conf_mismatch_is_refused(windows):
    with pytest.raises(ValueError, match="rebuild windows"):
        select_windows(windows, gate(mode="detector", detector={"min_conf": 0.5}))
