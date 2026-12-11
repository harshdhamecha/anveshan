"""Typed settings for Anveshan.

Loads configs/default.yaml and .env into a single Pydantic settings object.

Implemented sections: paths, perception, windows, gate (stage 1), captioning (stage 2), eval.gate_eval. The other sections (vllm, models,
indexing, agent, eval) are still stubs and are ignored when loading; they will be filled in by the
stages that use them.

Precedence (highest first): explicit kwargs, environment variables, .env, YAML. Environment overrides
use the ANVESHAN_ prefix and "__" for nesting, e.g. ANVESHAN_PERCEPTION__DETECTOR__MODEL=yolo11l.pt.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def _odd(v: int) -> int:
    if v < 1 or v % 2 == 0:
        raise ValueError(f"kernel size must be a positive odd integer, got {v}")
    return v


class PathsSettings(BaseModel):
    """Repo-relative paths are resolved against the repo root, so commands work from any cwd."""

    raw_videos: Path
    annotations: Path
    cache: Path
    index: Path
    eval: Path
    eval_videos: Path
    perception: Path
    models: Path
    runs: Path
    clips: Path = Path("data/clips")
    captions: Path = Path("data/captions")

    @field_validator("*")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


# ---------------------------------------------------------------- perception (stage 1)


class MotionSettings(BaseModel):
    blur_ksize: int = 5
    diff_pixel_threshold: int = Field(25, ge=0, le=255)
    mog2_history: int = Field(500, gt=0)
    mog2_var_threshold: float = Field(16.0, gt=0)
    mog2_warmup_s: float = Field(2.0, ge=0)
    open_ksize: int = 3

    _odd_kernels = field_validator("blur_ksize", "open_ksize")(_odd)


Rect = tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels (x2/y2 exclusive)


class OverlayManual(BaseModel):
    global_: list[Rect] = Field(default_factory=list, alias="global")
    per_video: dict[str, list[Rect]] = Field(default_factory=dict)

    model_config = {"populate_by_name": True}


class OverlaySettings(BaseModel):
    auto: bool = True
    diff_threshold: int = Field(25, ge=0, le=255)
    edge_band_frac: float = Field(0.25, gt=0, le=0.5)
    min_change_rate: float = Field(0.3, gt=0, le=1)
    max_ring_change_rate: float = Field(0.1, ge=0, le=1)
    min_tick_score: float = Field(0.6, ge=0)
    max_tick_score: float = Field(1.75, gt=0)
    pad_px: int = Field(4, ge=0)

    @model_validator(mode="after")
    def _tick_range(self) -> "OverlaySettings":
        if self.min_tick_score > self.max_tick_score:
            raise ValueError("overlay.min_tick_score must be <= max_tick_score")
        return self
    manual: OverlayManual = Field(default_factory=OverlayManual)


class DetectorSettings(BaseModel):
    model: str = "yolo11m.pt"
    imgsz: int = Field(640, gt=0)
    batch_size: int = Field(16, gt=0)
    store_conf: float = Field(0.25, ge=0, le=1)
    device: str = "cuda:0"


class TrackerSettings(BaseModel):
    config: Path = Path("configs/trackers/bytetrack_5fps.yaml")
    lost_track_s: float = Field(2.0, gt=0)

    @field_validator("config")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class PerceptionSettings(BaseModel):
    sample_fps: float = Field(5.0, gt=0, le=60)
    motion: MotionSettings = Field(default_factory=MotionSettings)
    overlay: OverlaySettings = Field(default_factory=OverlaySettings)
    detector: DetectorSettings = Field(default_factory=DetectorSettings)
    tracker: TrackerSettings = Field(default_factory=TrackerSettings)

    @property
    def track_buffer(self) -> int:
        # ultralytics 8.4.230 counts track_buffer in tracker updates (sampled frames), with no
        # frame-rate scaling, so seconds -> frames is done here.
        return max(1, round(self.tracker.lost_track_s * self.sample_fps))


# ---------------------------------------------------------------- windows and gate


MOTION_SIGNALS = ("diff_frac", "diff_mean", "mog2_frac")
MOTION_STATS = ("max", "mean", "p90")
MOTION_COLUMNS = tuple(f"{s}_{a}" for s in MOTION_SIGNALS for a in MOTION_STATS)


class WindowsSettings(BaseModel):
    length_s: float = Field(8.0, gt=0)
    stride_s: float = Field(6.0, gt=0)
    min_window_s: float = Field(2.0, ge=0)

    @model_validator(mode="after")
    def _stride_le_length(self) -> "WindowsSettings":
        # stride > length would leave gaps between windows that are never looked at
        if self.stride_s > self.length_s:
            raise ValueError(f"stride_s ({self.stride_s}) must be <= length_s ({self.length_s})")
        if self.min_window_s > self.length_s:
            raise ValueError("min_window_s must be <= length_s")
        return self


class GateMotionSettings(BaseModel):
    signal: str = "diff_frac_p90"
    threshold: float = Field(0.005, ge=0)

    @field_validator("signal")
    @classmethod
    def _known_signal(cls, v: str) -> str:
        if v not in MOTION_COLUMNS:
            raise ValueError(f"gate.motion.signal must be one of {MOTION_COLUMNS}, got {v!r}")
        return v


class GateDetectorSettings(BaseModel):
    classes: list[str] = Field(
        default_factory=lambda: ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
    )
    min_frames: int = Field(2, ge=1)
    min_conf: float = Field(0.4, ge=0, le=1)


GateMode = Literal["none", "motion", "detector", "motion_and_detector"]


class GateSettings(BaseModel):
    mode: GateMode = "motion_and_detector"
    heartbeat: bool = True
    heartbeat_s: float = Field(30.0, gt=0)
    motion: GateMotionSettings = Field(default_factory=GateMotionSettings)
    detector: GateDetectorSettings = Field(default_factory=GateDetectorSettings)


# ---------------------------------------------------------------- captioning (stage 2)


class GridSettings(BaseModel):
    length_s: float = Field(8.0, gt=0)
    stride_s: float = Field(6.0, gt=0)


class QwenCaptionSettings(BaseModel):
    tag: str = "qwen3vl8b-fp8"
    model: str = "Qwen/Qwen3-VL-8B-Instruct-FP8"
    base_url: str = "http://localhost:8000/v1"
    concurrency: int = Field(16, ge=1)
    server_video_fps: float = Field(2.0, gt=0)
    # Passed through to the chat completion unchanged; empty means the server applies the
    # model's own generation_config defaults (forcing temperature=0 caused repetition loops).
    sampling: dict[str, float | int] = Field(default_factory=dict)
    timeout_s: float = Field(180.0, gt=0)
    # Abandon (and retry once) an attempt that emits this many whitespace characters in a row.
    max_whitespace_run: int = Field(64, ge=8)


class GeminiCaptionSettings(BaseModel):
    tag: str = "gemini-3.8-flash"
    model: str = "gemini-3.8-flash"
    media_resolution: Literal[
        "MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"
    ] = "MEDIA_RESOLUTION_LOW"
    thinking_budget: int | None = 0
    thinking_level: Literal["MINIMAL", "LOW", "MEDIUM", "HIGH"] | None = None
    concurrency: int = Field(8, ge=1)
    max_retries: int = Field(5, ge=0)
    backoff_base_s: float = Field(2.0, gt=0)
    timeout_s: float = Field(120.0, gt=0)
    price_input_per_mtok: float = Field(ge=0)  # no default: prices must come from config
    price_output_per_mtok: float = Field(ge=0)
    cost_confirm_usd: float = Field(2.0, ge=0)

    @model_validator(mode="after")
    def _one_thinking_knob(self) -> "GeminiCaptionSettings":
        if (self.thinking_budget is None) == (self.thinking_level is None):
            raise ValueError("set exactly one of gemini.thinking_budget and gemini.thinking_level")
        return self


class CaptioningSettings(BaseModel):
    fps: float = Field(2.0, gt=0, le=30)
    clip_crf: int = Field(18, ge=0, le=51)
    max_events: int = Field(5, ge=1)
    max_tokens: int = Field(768, gt=0)
    prompt_version: int = Field(1, ge=1)
    grid: GridSettings = Field(default_factory=GridSettings)
    windows_from: str = "yolo11m.pt"
    qwen: QwenCaptionSettings = Field(default_factory=QwenCaptionSettings)
    gemini: GeminiCaptionSettings


# ---------------------------------------------------------------- not implemented yet (stubs)


class VllmSettings(BaseModel):
    pass


class ModelSettings(BaseModel):
    pass


class ModelsSettings(BaseModel):
    pass


class IndexingSettings(BaseModel):
    pass


class AgentSettings(BaseModel):
    pass


class GateEvalAnnotations(BaseModel):
    dev: Path
    test: Path

    @field_validator("*")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class GateEvalSettings(BaseModel):
    """anveshan.eval.gate_eval: how well each gate setting keeps UCA events (recall vs skip rate)."""

    annotations: GateEvalAnnotations
    sweep: Path
    grids: list[str] = Field(default_factory=lambda: ["8/6", "4/3"])  # "W/S" in seconds
    detectors: list[str] = Field(default_factory=lambda: ["yolo11m.pt", "yolo11l.pt"])
    recall_tau: float = Field(0.5, gt=0, le=1)
    targets: list[float] = Field(default_factory=lambda: [0.95, 0.98, 0.99])
    full_tolerance_s: float = Field(0.05, ge=0)
    duration_mismatch_s: float = Field(1.0, ge=0)
    duration_buckets_s: list[float] = Field(default_factory=lambda: [2.0, 8.0])
    timeline_sentence_chars: int = Field(60, gt=0)

    @field_validator("sweep")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class EvalSettings(BaseModel):
    # Only the keys used by typed code are modelled; eval.selection etc. are read by scripts.
    gate_eval: GateEvalSettings | None = None


# ---------------------------------------------------------------- root


class Settings(BaseSettings):
    paths: PathsSettings
    perception: PerceptionSettings = Field(default_factory=PerceptionSettings)
    windows: WindowsSettings = Field(default_factory=WindowsSettings)
    gate: GateSettings = Field(default_factory=GateSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    captioning: CaptioningSettings | None = None
    # From .env (GEMINI_API_KEY, no prefix). SecretStr keeps it out of reprs and logs.
    gemini_api_key: SecretStr | None = Field(None, validation_alias="GEMINI_API_KEY")

    model_config = SettingsConfigDict(
        yaml_file=DEFAULT_CONFIG,
        env_file=ROOT / ".env",
        env_prefix="ANVESHAN_",
        env_nested_delimiter="__",
        extra="ignore",  # YAML sections that are still stubs, and unrelated .env keys
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings, env_settings, dotenv_settings, YamlConfigSettingsSource(settings_cls))


def load_settings(config_path: Path | str | None = None, **overrides) -> Settings:
    """Load settings from the default YAML, or from another YAML file (e.g. in tests)."""
    if config_path is None:
        return Settings(**overrides)

    class _Settings(Settings):
        model_config = SettingsConfigDict(**{**Settings.model_config, "yaml_file": Path(config_path)})

    return _Settings(**overrides)
