import pytest
from pydantic import ValidationError

from anveshan.config import (
    GateSettings,
    OverlaySettings,
    WindowsSettings,
    load_settings,
)


def test_default_config_loads():
    s = load_settings()
    assert s.windows.length_s == 8 and s.windows.stride_s == 6
    assert s.perception.sample_fps == 5
    assert s.perception.track_buffer == 10
    assert s.paths.perception.is_absolute()
    assert s.paths.runs.is_absolute()


def test_stride_must_not_exceed_length():
    with pytest.raises(ValidationError, match="stride_s"):
        WindowsSettings(length_s=8, stride_s=9)
    with pytest.raises(ValidationError):
        WindowsSettings(length_s=8, stride_s=0)


def test_gate_validation():
    with pytest.raises(ValidationError):
        GateSettings(mode="sometimes")
    with pytest.raises(ValidationError, match="gate.motion.signal"):
        GateSettings.model_validate({"motion": {"signal": "diff_frac_p50"}})
    with pytest.raises(ValidationError):
        GateSettings.model_validate({"detector": {"min_conf": 1.5}})


def test_overlay_tick_range():
    with pytest.raises(ValidationError):
        OverlaySettings(min_tick_score=2, max_tick_score=1)


def test_env_override(monkeypatch):
    monkeypatch.setenv("ANVESHAN_PERCEPTION__DETECTOR__MODEL", "yolo11l.pt")
    assert load_settings().perception.detector.model == "yolo11l.pt"
