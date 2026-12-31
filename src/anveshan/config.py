"""Typed settings for Anveshan.

Loads configs/default.yaml and .env into a single Pydantic settings object.

Implemented sections: paths, perception, windows, gate (stage 1), captioning (stage 2), judge (stage 3a),
eval.gate_eval, eval.judge_select, eval.caption_metrics, eval.gate_impact, index (stage 4), eval.retrieval,
models and tools (stage 5), eval.questions (stage 6), rag, all_captions, action and agent (stage 7). The other sections (vllm, indexing) are still stubs and are ignored when loading; they will be filled in by the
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
    eval: Path
    eval_videos: Path
    perception: Path
    models: Path
    runs: Path
    clips: Path = Path("data/clips")
    captions: Path = Path("data/captions")
    judge: Path = Path("data/judge")
    embedding_models: Path = Path("data/models/embeddings")
    evidence_clips: Path = Path("data/evidence_clips")
    zoom_cache: Path = Path("data/zoom")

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


class GateTrackSettings(BaseModel):
    """Stage 1c `track` mode: keep a window when a tracked object of `classes` is active. Every number is
    object-relative (body sizes, see anveshan.ingest.track_activity) or in seconds, never a dataset
    quantile. No defaults: values come from the sweep file or the config that sets this mode."""

    classes: list[str]
    min_conf: float = Field(ge=0, le=1)  # boxes counted for geometry; tracks below it never qualify
    min_obs: int = Field(ge=2)  # strong boxes a track needs in the window for travel / shape
    travel_min: float | None = Field(ge=0)  # null = travel off
    shape_min: float | None = Field(ge=0)  # null = shape off
    shape_min_size_px: float = Field(ge=0)  # shape ignored for smaller boxes (sqrt(w*h))
    entry_min_track_s: float | None = Field(ge=0)  # entry/exit counts for tracks at least this long; null = off


GateMode = Literal["none", "motion", "detector", "motion_and_detector", "track"]


class GateSettings(BaseModel):
    mode: GateMode = "motion_and_detector"
    heartbeat: bool = True
    heartbeat_s: float = Field(30.0, gt=0)
    motion: GateMotionSettings = Field(default_factory=GateMotionSettings)
    detector: GateDetectorSettings = Field(default_factory=GateDetectorSettings)
    track: GateTrackSettings | None = None  # required by mode `track`, ignored by the others

    @model_validator(mode="after")
    def _track_needs_settings(self) -> "GateSettings":
        if self.mode == "track" and self.track is None:
            raise ValueError("gate mode `track` needs a `track:` section")
        return self


# ---------------------------------------------------------------- captioning (stage 2)


class GridSettings(BaseModel):
    length_s: float = Field(8.0, gt=0)
    stride_s: float = Field(6.0, gt=0)


class QwenCaptionSettings(BaseModel):
    tag: str = "qwen3vl8b-fp8"
    # Stage 2's v1 captions; readers that must stay on them (Stage 3a labels, Stage 3c baselines) use this.
    stage2_tag: str = "qwen3vl8b-fp8"
    prompt_version: int | None = Field(None, ge=1)  # None: captioning.prompt_version
    upscale: float = Field(1.0, ge=1.0, le=4.0)
    upscale_interpolation: Literal["cubic", "linear", "nearest"] = "cubic"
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


# ---------------------------------------------------------------- caption judge (stage 3a)


class JudgeModelSettings(BaseModel):
    """One judge model. Prices have no defaults: they must come from config."""

    id: str                                   # exact API model ID
    label: str                                # short name for reports and run files
    provider: Literal["anthropic"] = "anthropic"   # an "openai" provider would be one more client class
    # How thinking is switched off differs per model: Haiku 5.5 takes "disabled", Sonnet 5.5 rejects
    # it and only offers "between_tools" (no tools in the request -> no thinking at all).
    thinking: Literal["disabled", "between_tools"]
    price_input_per_mtok: float = Field(ge=0)
    price_output_per_mtok: float = Field(ge=0)
    price_cache_read_per_mtok: float = Field(ge=0)
    price_cache_write_per_mtok: float = Field(ge=0)


class JudgeSettings(BaseModel):
    prompt_version: int = Field(1, ge=1)
    max_tokens: int = Field(300, gt=0)
    # "xhigh"/"max" are excluded: with thinking off, both models only accept effort <= high.
    effort: Literal["low", "medium", "high"] = "medium"
    concurrency: int = Field(8, ge=1)
    max_retries: int = Field(4, ge=0)
    timeout_s: float = Field(60.0, gt=0)
    cost_confirm_usd: float = Field(1.0, ge=0)
    batch_discount: float = Field(0.5, gt=0, le=1)
    selected: str | None = None  # id or label of the judge used by default (decision 0008)
    models: list[JudgeModelSettings]

    @model_validator(mode="after")
    def _unique_ids(self) -> "JudgeSettings":
        ids = [m.id for m in self.models]
        if len(set(ids)) != len(ids) or len({m.label for m in self.models}) != len(ids):
            raise ValueError("judge.models: ids and labels must be unique")
        if self.selected is not None and self.selected not in {k for m in self.models for k in (m.id, m.label)}:
            raise ValueError(f"judge.selected {self.selected!r} names no judge in judge.models")
        return self

    def model(self, key: str) -> JudgeModelSettings:
        """Look a judge up by id or label."""
        for m in self.models:
            if key in (m.id, m.label):
                return m
        raise KeyError(f"no judge {key!r} in judge.models")


# ---------------------------------------------------------------- event index (stage 4)


class DatabaseSettings(BaseModel):
    """Postgres connection; the password is Settings.postgres_password (.env), never in YAML."""

    host: str = "127.0.0.1"
    port: int = Field(5432, gt=0)
    name: str
    test_name: str
    user: str


class EmbeddingModelSettings(BaseModel):
    name: str  # model id for the provider
    provider: Literal["fastembed", "openai_http"]
    dim: int = Field(gt=0)
    batch_size: int = Field(32, ge=1)
    query_instruction: str = ""  # prepended to queries once, by our code; documents get none
    group_min_similarity: float | None = Field(None, gt=0, le=1)  # None: grouping refuses to run
    base_url: str | None = None  # openai_http only
    timeout_s: float = Field(60.0, gt=0)

    @model_validator(mode="after")
    def _url(self) -> "EmbeddingModelSettings":
        if self.provider == "openai_http" and not self.base_url:
            raise ValueError(f"embedding model {self.name}: provider openai_http needs base_url")
        return self


class IvfSettings(BaseModel):
    lists: int = Field(gt=0)
    probes: int = Field(gt=0)


class HnswSettings(BaseModel):
    m: int = Field(gt=1)
    ef_construction: int = Field(gt=0)
    ef_search: int = Field(gt=0)


SearchMethod = Literal["flat", "ivf", "hnsw"]


class SearchSettings(BaseModel):
    method: SearchMethod = "flat"
    k: int = Field(5, ge=1)
    candidate_multiplier: int = Field(4, ge=1)
    ivf: IvfSettings
    hnsw: HnswSettings
    iterative_scan: Literal["off", "relaxed_order", "strict_order"] = "relaxed_order"
    max_scan_tuples: int = Field(20000, gt=0)


class KeywordSettings(BaseModel):
    ts_config: str = "english"
    candidates: int = Field(100, ge=1)
    rrf_k: int = Field(60, ge=1)


class RerankModelSettings(BaseModel):
    name: str  # model id as served
    base_url: str  # OpenAI-compatible root, e.g. http://localhost:8002/v1 (vLLM /score lives under it)
    format: Literal["qwen3", "plain"]  # qwen3: the yes/no prompt with an instruction; plain: (query, doc) pair
    instruction: str | None = None  # format qwen3 only
    batch_size: int = Field(64, ge=1)
    timeout_s: float = Field(60.0, gt=0)

    @model_validator(mode="after")
    def _instruction(self) -> "RerankModelSettings":
        if self.format == "qwen3" and not self.instruction:
            raise ValueError(f"reranker {self.name}: format qwen3 needs an instruction")
        return self


class RerankSettings(BaseModel):
    enabled: bool = False
    model: str
    top_n: int = Field(20, ge=1)
    models: dict[str, RerankModelSettings]

    @model_validator(mode="after")
    def _known(self) -> "RerankSettings":
        if self.model not in self.models:
            raise ValueError(f"index.rerank.model {self.model!r} is not in index.rerank.models")
        return self


class IndexSettings(BaseModel):
    database: DatabaseSettings
    default_model: str
    text_template: str
    models: dict[str, EmbeddingModelSettings]
    search: SearchSettings
    keyword: KeywordSettings = Field(default_factory=KeywordSettings)
    rerank: RerankSettings | None = None

    @model_validator(mode="after")
    def _default_known(self) -> "IndexSettings":
        if self.default_model not in self.models:
            raise ValueError(f"index.default_model {self.default_model!r} is not in index.models")
        return self


# ---------------------------------------------------------------- not implemented yet (stubs)


class VllmSettings(BaseModel):
    pass


# ---------------------------------------------------------------- model roles and tools (stage 5)


VisionName = Literal["gemini", "qwen"]  # each is a captioning.<name> block: its model, caption tag and server


class PlannerModelSettings(BaseModel):
    provider: Literal["gemini", "vllm", "llamacpp", "claude_code"]
    model: str
    base_url: str | None = None
    thinking_budget: int | None = None
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = None
    max_tokens: int | None = Field(None, gt=0)  # instead of the caller's cap
    seed: int | None = None  # local servers (vllm, llamacpp) only
    sampling: dict[str, float] = Field(default_factory=dict)  # local only: sent with each request; empty: the model's own
    reasoning_effort: Literal["low", "medium", "high"] | None = None  # llamacpp only: how long gpt-oss thinks
    enable_thinking: bool | None = None  # vllm only: the chat template's switch; None: the template's default
    strict_yes_no: bool = False  # local only: a yes/no question can only be answered yes or no (answer.asks_yes_no)
    describe_format: bool = False  # local only: tell the agent's planner the answer format, not only enforce it
    timeout_s: float = Field(180, gt=0)  # not for Gemini: its timeout is captioning.gemini.timeout_s
    effort: Literal["low", "medium", "high"] = "medium"  # claude_code only
    concurrency: int = Field(4, ge=1)  # claude_code and llamacpp only
    max_input_tokens: int | None = Field(None, gt=0)  # instead of agent.max_input_tokens
    agent_prompt_version: int | None = Field(None, ge=1)  # instead of agent.prompt_version
    tools_prompt_version: int | None = None  # claude_code only: docs/prompts/claude_tools_v<N>.md, to plan for the agent
    price_input_per_mtok: float | None = Field(None, ge=0)  # gemini only, for another model than captioning.gemini's
    price_output_per_mtok: float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _both_prices(self) -> "PlannerModelSettings":
        if (self.price_input_per_mtok is None) != (self.price_output_per_mtok is None):
            raise ValueError(f"planner {self.model}: set both prices or neither")
        return self

    @model_validator(mode="after")
    def _one_thinking_knob(self) -> "PlannerModelSettings":
        if self.thinking_budget is not None and self.thinking_level is not None:
            raise ValueError(f"planner {self.model}: set only one of thinking_budget and thinking_level")
        return self

    @model_validator(mode="after")
    def _url(self) -> "PlannerModelSettings":
        if self.provider in ("vllm", "llamacpp") and not self.base_url:
            raise ValueError(f"planner {self.model}: provider {self.provider} needs base_url")
        return self


class ModelsSettings(BaseModel):
    vision: list[VisionName] = Field(default_factory=lambda: ["gemini", "qwen"])
    planner: dict[str, PlannerModelSettings] = Field(default_factory=dict)
    main_planner: str = "gemini"  # a name in `planner`

    @model_validator(mode="after")
    def _main_planner_exists(self) -> "ModelsSettings":
        if self.planner and self.main_planner not in self.planner:
            raise ValueError(f"models.main_planner {self.main_planner!r} is not in models.planner")
        return self


class ToolSearchSettings(BaseModel):
    k: int = Field(5, ge=1)
    max_k: int = Field(10, ge=1)
    show_score: bool = False

    @model_validator(mode="after")
    def _k(self) -> "ToolSearchSettings":
        if self.k > self.max_k:
            raise ValueError("tools.search.k must be <= max_k")
        return self


class ToolTimelineSettings(BaseModel):
    max_events: int = Field(20, ge=1)


MediaResolution = Literal["MEDIA_RESOLUTION_LOW", "MEDIA_RESOLUTION_MEDIUM", "MEDIA_RESOLUTION_HIGH"]


class ToolZoomSettings(BaseModel):
    prompt_version: int = Field(1, ge=1)
    max_frames: int = Field(32, ge=2)
    max_fps: float = Field(5.0, gt=0)
    min_span_s: float = Field(2.0, gt=0)
    max_span_s: float = Field(16.0, gt=0)
    frame_budget: int = Field(96, ge=1)
    max_calls: int = Field(4, ge=1)
    max_tokens: dict[VisionName, int] = Field(default_factory=lambda: {"gemini": 4096, "qwen": 400})
    upscale: dict[VisionName, float] = Field(default_factory=lambda: {"gemini": 1.0, "qwen": 2.0})
    gemini_media_resolution: MediaResolution = "MEDIA_RESOLUTION_LOW"
    default_region: Literal["people", "whole"] = "people"
    crop_pad_frac: float = Field(0.1, ge=0, le=1)
    crop_long_side: int = Field(640, ge=32)
    interpolation: Literal["cubic", "linear", "nearest"] = "cubic"
    look_again: bool = False

    @model_validator(mode="after")
    def _spans(self) -> "ToolZoomSettings":
        if self.min_span_s > self.max_span_s:
            raise ValueError("tools.zoom.min_span_s must be <= max_span_s")
        if any(v < 1 for v in self.upscale.values()):
            raise ValueError("tools.zoom.upscale values must be >= 1")
        if set(self.max_tokens) != {"gemini", "qwen"} or any(v < 1 for v in self.max_tokens.values()):
            raise ValueError("tools.zoom.max_tokens needs a value >= 1 for both gemini and qwen")
        return self


class ToolBoundariesSettings(BaseModel):
    """Stage 7b: find_boundaries. Its frames and calls come out of tools.zoom's budget."""

    prompt_version: int = Field(1, ge=1)
    frame_style: Literal["strip", "labelled"] = "strip"
    max_frames: int = Field(32, ge=2)
    max_fps: float = Field(5.0, gt=0)
    min_span_s: float = Field(2.0, gt=0)
    max_span_s: float = Field(32.0, gt=0)
    pad_s: float = Field(8.0, ge=0)
    max_looks: int = Field(3, ge=1)
    max_tokens: dict[VisionName, int] = Field(default_factory=lambda: {"gemini": 4096, "qwen": 400})
    strip_px: int = Field(28, ge=12)
    jpeg_quality: int = Field(95, ge=1, le=100)

    @model_validator(mode="after")
    def _spans(self) -> "ToolBoundariesSettings":
        if self.min_span_s > self.max_span_s:
            raise ValueError("tools.boundaries.min_span_s must be <= max_span_s")
        if self.pad_s * 2 >= self.max_span_s:
            raise ValueError("tools.boundaries.pad_s must be under half of max_span_s")
        return self


class ToolTracksSettings(BaseModel):
    person_classes: list[str] = Field(default_factory=lambda: ["person"])
    vehicle_classes: list[str] = Field(default_factory=lambda: ["bicycle", "car", "motorcycle", "bus", "truck"])
    edge_frac: float = Field(0.05, ge=0, le=0.5)
    join_gap_s: float = Field(1.5, ge=0)
    join_dist_frac: float = Field(0.1, ge=0, le=1)
    min_len_s: float = Field(0.6, ge=0)
    max_tracks: int = Field(15, ge=1)


class ToolClipSettings(BaseModel):
    ffmpeg: str = "ffmpeg"
    pad_s: float = Field(1.0, ge=0)
    max_len_s: float = Field(60.0, gt=0)
    crf: int = Field(20, ge=0, le=51)
    preset: str = "veryfast"


class ZoomEvalSettingsGrid(BaseModel):
    """One model's G3 zoom settings; every combination is run (duplicates collapse, e.g. crop ignores upscale)."""

    upscale: list[float] = Field(default_factory=lambda: [1.0])
    media_resolution: list[MediaResolution] | None = None  # Gemini only
    max_frames: list[int] = Field(default_factory=lambda: [32])
    region: list[Literal["whole", "crop"]] = Field(default_factory=lambda: ["whole"])


class ToolEvalSettings(BaseModel):
    split: Literal["dev"] = "dev"
    seed: int = 42
    n_boot: int = Field(2000, ge=100)
    stage4_eval_run: Path
    gemini_cost_confirm_usd: float = Field(2.0, ge=0)
    neg_min_gap_s: float = Field(2.0, ge=0)
    boundary_window_s: float = Field(8.0, gt=0)
    precision_target: float = Field(0.9, gt=0, le=1)
    auroc_rule: float = Field(0.8, gt=0, le=1)
    qwen_settings: ZoomEvalSettingsGrid = Field(default_factory=ZoomEvalSettingsGrid)
    gemini_settings: ZoomEvalSettingsGrid = Field(default_factory=ZoomEvalSettingsGrid)

    @field_validator("stage4_eval_run")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class ToolsSettings(BaseModel):
    prompt_version: int = Field(1, ge=1)
    window_set: Literal["gated", "all"] = "gated"
    search: ToolSearchSettings = Field(default_factory=ToolSearchSettings)
    timeline: ToolTimelineSettings = Field(default_factory=ToolTimelineSettings)
    zoom: ToolZoomSettings = Field(default_factory=ToolZoomSettings)
    boundaries: ToolBoundariesSettings = Field(default_factory=ToolBoundariesSettings)
    tracks: ToolTracksSettings = Field(default_factory=ToolTracksSettings)
    clip: ToolClipSettings = Field(default_factory=ToolClipSettings)
    eval: ToolEvalSettings | None = None


class McpZoomSettings(BaseModel):
    max_calls: int = Field(50, ge=1)
    frame_budget: int = Field(1600, ge=1)


class McpHttpSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(8765, ge=1, le=65535)
    path: str = "/mcp"
    session_idle_s: float = Field(1800.0, gt=0)
    max_sessions: int = Field(8, ge=1)

    @field_validator("path")
    @classmethod
    def _slash(cls, v: str) -> str:
        if not v.startswith("/"):
            raise ValueError("mcp.http.path must start with '/'")
        return v


class McpSettings(BaseModel):
    """Stage 5b: the MCP server (decision 0018)."""

    prompt_version: int = Field(1, ge=1)
    vision: VisionName = "gemini"
    splits: list[Literal["dev", "test"]] = Field(default_factory=lambda: ["dev", "test"], min_length=1)
    transport: Literal["stdio", "http"] = "stdio"
    zoom: McpZoomSettings = Field(default_factory=McpZoomSettings)
    http: McpHttpSettings = Field(default_factory=McpHttpSettings)


class IndexingSettings(BaseModel):
    pass


class AgentSettings(BaseModel):
    """Stage 7b: anveshan.agent.loop."""

    prompt_version: int = Field(ge=1)
    tool_sets: dict[str, list[str]]
    main_tool_set: str
    max_steps: int = Field(ge=2)
    max_input_tokens: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    max_question_chars: int = Field(gt=0)

    @model_validator(mode="after")
    def _main(self) -> "AgentSettings":
        if self.main_tool_set not in self.tool_sets:
            raise ValueError("agent.main_tool_set must be one of agent.tool_sets")
        return self


class ActionSettings(BaseModel):
    prompt_version: int = Field(ge=1)
    max_tokens: int = Field(gt=0)


class RagSettings(BaseModel):
    prompt_version: int = Field(ge=1)
    k: int = Field(ge=1)
    caption_order: Literal["match", "time"]
    max_tokens: int = Field(gt=0)


class AllCaptionsSettings(BaseModel):
    prompt_version: int = Field(ge=1)
    max_tokens: int = Field(gt=0)
    max_caption_tokens: int = Field(gt=0)


class LangSmithSettings(BaseModel):
    endpoint: str
    project: str
    monthly_traces: int = Field(ge=0)
    flush_timeout_s: float = Field(gt=0)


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


class JudgeSelectSettings(BaseModel):
    """anveshan.eval.judge_select: choose the caption judge on hand-labelled events."""

    seed: int = 42
    grid: str = "8/6"
    annotations: Path
    sentence_labels: Path
    version: int = Field(1, ge=1)
    labels_version: int = Field(1, ge=1)
    relabel_version: int = Field(2, ge=1)
    relabel_control_ratio: float = Field(1.0, ge=0)
    n_total: int = Field(40, gt=0)
    n_crime: int = Field(32, ge=0)
    n_normal: int = Field(8, ge=0)
    min_per_category: int = Field(2, ge=0)
    max_per_video: int = Field(3, ge=1)
    min_short: int = Field(6, ge=0)
    short_s: float = Field(2.0, gt=0)
    min_overlap_s: float = Field(1.0, gt=0)
    projection_calls: int = Field(1600, gt=0)
    agreement_floor: float = Field(0.85, ge=0, le=1)
    consistency_floor: float = Field(0.95, ge=0, le=1)
    bias_ratio: float = Field(2.0, ge=1)
    tie_items: int = Field(2, ge=0)

    @field_validator("annotations", "sentence_labels")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v

    @model_validator(mode="after")
    def _sizes(self) -> "JudgeSelectSettings":
        if self.n_crime + self.n_normal != self.n_total:
            raise ValueError("eval.judge_select: n_crime + n_normal must equal n_total")
        return self


class CaptionMetricsSettings(BaseModel):
    """Stage 3b: anomaly labels for dev UCA sentences (Part A) and caption-stage metrics."""

    seed: int = 42
    split: Literal["dev"] = "dev"  # test data is never read by this stage
    grid: str = "8/6"
    annotations: Path
    sentence_labels: Path
    uncertain_flags: Path
    answers: list[Path]
    labels_version: int = Field(1, ge=1)
    verify_normal_sample: int = Field(30, ge=0)
    min_overlap_s: float = Field(1.0, gt=0)
    dryrun_videos: list[str] = Field(default_factory=list)
    dryrun_show: int = Field(5, ge=0)
    judge_per_call_usd: float = Field(0.006, gt=0)
    person_min_conf: float = Field(0.4, ge=0, le=1)
    person_words: list[str] = Field(default_factory=list)
    spotcheck_per_model: int = Field(10, ge=0)
    bootstrap_resamples: int = Field(2000, ge=100)
    gemini_prices: dict[str, dict[str, float | str]]

    @field_validator("annotations", "sentence_labels", "uncertain_flags")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v

    @field_validator("answers")
    @classmethod
    def _absolute_list(cls, v: list[Path]) -> list[Path]:
        return [p if p.is_absolute() else ROOT / p for p in v]


class GateImpactGate(BaseModel):
    """One shortlisted gate for Stage 3c: a Stage 1b setting ID and its exact parameters.

    The parameters are resolved (absolute motion threshold, not a quantile) so the config alone says
    what the gate does; gate_impact checks them against Stage 1b's settings.csv on every run.
    """

    id: str
    mode: GateMode
    heartbeat: bool = False
    signal: str | None = None
    threshold: float | None = None
    min_conf: float | None = None
    min_frames: int | None = None
    classes: list[str] | None = None
    # mode track only (Stage 1c): object-relative thresholds, see GateTrackSettings
    min_obs: int | None = None
    travel_min: float | None = None
    shape_min: float | None = None
    shape_min_size_px: float | None = None
    entry_min_track_s: float | None = None

    @model_validator(mode="after")
    def _params(self) -> "GateImpactGate":
        if self.mode in ("motion", "motion_and_detector") and (self.signal is None or self.threshold is None):
            raise ValueError(f"gate {self.id}: mode {self.mode} needs signal and threshold")
        if self.mode in ("detector", "motion_and_detector") and (
                self.min_conf is None or self.min_frames is None or not self.classes):
            raise ValueError(f"gate {self.id}: mode {self.mode} needs min_conf, min_frames and classes")
        if self.mode == "track" and (self.min_conf is None or self.min_obs is None or not self.classes
                                     or self.shape_min_size_px is None):
            raise ValueError(f"gate {self.id}: mode track needs classes, min_conf, min_obs and shape_min_size_px")
        return self


class GateImpactSettings(BaseModel):
    """Stage 3c: what each shortlisted gate does to caption recall and cost (anveshan.eval.gate_impact).

    Grid, split, labels, prices, seed and bootstrap size come from eval.caption_metrics.
    """

    gate_eval_run: Path  # Stage 1b run: settings.csv (coverage recall, skip rate per setting)
    caption_judge_run: Path  # Stage 3b dense judge results (the reference)
    caption_metrics_run: Path  # Stage 3b dense metrics (reference numbers, cost)
    skip_targets: list[float] = Field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    dryrun_examples: int = Field(3, ge=0)  # partly-gated events judged and shown by `dryrun`
    activity_shares: list[float] = Field(default_factory=lambda: [0.05, 0.10, 0.25, 0.50])  # cost sensitivity
    shortlist: list[GateImpactGate] = Field(default_factory=list)

    @field_validator("gate_eval_run", "caption_judge_run", "caption_metrics_run")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v

    @model_validator(mode="after")
    def _unique(self) -> "GateImpactSettings":
        ids = [g.id for g in self.shortlist]
        if len(ids) != len(set(ids)):
            raise ValueError("eval.gate_impact.shortlist: duplicate ids")
        return self


class TrackGateSanityCase(BaseModel):
    """One hand-picked (video, track, interval) whose signals are checked by eye in Stage 1c Part A."""

    label: str
    video_id: str
    track_id: int
    start: float
    end: float


class TrackGateSettings(BaseModel):
    """Stage 1c: track-activity gate signals and comparisons (anveshan.eval.track_gate). No threshold here
    is a dataset quantile: every number is in object-relative units (body sizes) or seconds."""

    split: Literal["dev"] = "dev"
    grid: str = "8/6"
    detector: str  # Stage 1 weights file whose detections/tracks are used
    class_groups: dict[str, list[str]]  # e.g. person: [person], vehicle: [car, ...]
    min_conf: float = Field(ge=0, le=1)  # boxes counted for geometry
    min_obs: int = Field(ge=2)  # strong boxes a track needs in a window for travel/shape
    min_track_s: float = Field(ge=0)  # shorter tracks never count as an entry/exit
    min_shape_size_px: float = Field(ge=0)  # shape is ignored for smaller boxes (pixel jitter)
    preview_travel: list[float]  # Part A keep-rate preview only (no coverage)
    preview_shape: list[float]
    sanity_cases: list[TrackGateSanityCase] = Field(default_factory=list)
    sweep: Path  # Part B sweep file; `compare` reads the latest gate_eval run made from it
    reference_run: Path  # Stage 1b run: motion Pareto front for plots + the existing-gates reproduction check
    shortlist_skip_targets: list[float] = Field(default_factory=list)  # Part C: one track Pareto point per target

    @field_validator("sweep", "reference_run")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class QwenTuningKeepRule(BaseModel):
    min_recall_gain: float = Field(ge=0)
    noise_multiplier: float = Field(ge=0)
    max_events_per_window_rise: float = Field(ge=0)


class QwenVideoTokens(BaseModel):
    patch_px: int = Field(gt=0)
    temporal_patch: int = Field(ge=1)
    overhead_per_pair: int = Field(ge=0)
    overhead_fixed: int = Field(0, ge=0)


class QwenTuningSettings(BaseModel):
    """Stage 3c: Qwen3-VL-8B caption tuning on dev (anveshan.eval.qwen_tuning)."""

    split_version: int = Field(ge=1)
    seed: int = 42
    n_tuning: int = Field(ge=1)
    min_normal_tuning: int = Field(ge=0)
    experiments_dir: Path
    cache_dir: str  # folder under paths.captions holding every tuning cache (apart from the chosen models)
    keep_rule: QwenTuningKeepRule
    upscale_interpolation: Literal["cubic", "linear", "nearest"] = "cubic"
    qwen_video_tokens: QwenVideoTokens
    gemini_cost_stop_factor: float = Field(gt=1)

    @field_validator("experiments_dir")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class RetrievalSettings(BaseModel):
    """Stage 4: search quality on dev (anveshan.eval.retrieval)."""

    split: Literal["dev"] = "dev"
    gate_id: str
    ungated_judge_run: Path
    gated_judge_run: Path
    ks: list[int] = Field(default_factory=lambda: [1, 5, 10])
    mrr_k: int = Field(10, ge=1)
    repeat_similarity: float = Field(0.85, gt=0, le=1)
    random_shuffles: int = Field(1000, ge=1)
    n_failures: int = Field(10, ge=0)
    latency_warmup: int = Field(20, ge=0)
    latency_runs: int = Field(200, ge=1)

    @field_validator("ungated_judge_run", "gated_judge_run")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class RetrievalExperimentsSettings(BaseModel):
    """Stage 4 follow-up experiments (anveshan.eval.retrieval_experiments)."""

    text_variants: dict[str, str]  # name -> template over who, action, where, objects, scene
    query_instructions: dict[str, dict[str, str]] = Field(default_factory=dict)  # model -> name -> instruction
    rerank_instructions: dict[str, str] = Field(default_factory=dict)  # name -> instruction (format qwen3)
    rerank_top_n: list[int] = Field(default_factory=lambda: [20, 50])
    ceiling_ks: list[int] = Field(default_factory=lambda: [5, 10, 20, 50])
    query_length_buckets: list[int] = Field(default_factory=lambda: [6, 10])


QuestionKind = Literal["find", "next", "order_yes", "order_no", "never_same", "never_other"]


class QuestionsSettings(BaseModel):
    """Stage 6: the question set (anveshan.eval.questions)."""

    annotations: dict[Literal["dev", "test"], Path]
    seed: int = 42
    sizes: dict[Literal["dev", "test", "preview"], dict[QuestionKind, int]]
    next_max_gap_s: float = Field(ge=0)
    max_matches: int = Field(ge=1)
    min_sentence_words: int = Field(ge=1)
    max_length_ratio: dict[Literal["medium", "hard"], float]
    hard_max_words: dict[Literal["find", "next", "order", "never"], int]
    hard_typo_share: float = Field(ge=0, le=1)
    appearance_words: list[str]
    confusable_categories: list[list[str]]
    rewrite_model: str  # id or label in judge.models
    check_model: str
    prompt_versions: dict[Literal["easy", "medium", "hard", "check"], int]
    max_tokens: int = Field(300, gt=0)
    call_usd_estimate: float = Field(gt=0)
    cost_confirm_usd: float = Field(1.0, ge=0)
    review_sizes: dict[Literal["find", "next", "order", "never"], int]  # events on the hand-check page
    review_lead_s: float = Field(3.0, ge=0)

    @field_validator("annotations")
    @classmethod
    def _absolute(cls, v: dict[str, Path]) -> dict[str, Path]:
        return {k: p if p.is_absolute() else ROOT / p for k, p in v.items()}

    @field_validator("sizes")
    @classmethod
    def _balanced(cls, v: dict) -> dict:
        for name, sizes in v.items():
            if sizes.get("order_yes", 0) != sizes.get("order_no", 0):
                raise ValueError(f"eval.questions.sizes.{name}: order_yes and order_no must be equal")
        return v


class HarnessSettings(BaseModel):
    """Stage 7a: anveshan.eval.harness."""

    questions: dict[Literal["dev", "test"], Path]
    groups: Path
    iou_thresholds: list[float]
    main_iou: float = Field(gt=0, le=1)
    concurrency: int = Field(ge=1)
    n_boot: int = Field(gt=0)
    seed: int = 42
    usd_per_question: dict[str, float]
    cost_confirm_usd: float = Field(ge=0)
    max_run_usd: float = Field(gt=0)

    @field_validator("questions")
    @classmethod
    def _absolute(cls, v: dict[str, Path]) -> dict[str, Path]:
        return {k: p if p.is_absolute() else ROOT / p for k, p in v.items()}

    @field_validator("groups")
    @classmethod
    def _groups(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v

    @model_validator(mode="after")
    def _main(self) -> "HarnessSettings":
        if self.main_iou not in self.iou_thresholds:
            raise ValueError("eval.harness.main_iou must be one of iou_thresholds")
        return self


class BoundaryEvalSettings(BaseModel):
    """Stage 7b Part C3: anveshan.eval.boundary_eval."""

    seed: int = 42
    n_boot: int = Field(2000, ge=100)
    answers_from: Path
    first_n: dict[Literal["near", "correct", "wrong", "never"], int]
    never_span_s: float = Field(gt=0)
    usd_per_item: dict[Literal["strip", "labelled"], float]
    concurrency: int = Field(16, ge=1)

    @field_validator("answers_from")
    @classmethod
    def _absolute(cls, v: Path) -> Path:
        return v if v.is_absolute() else ROOT / v


class EvalSettings(BaseModel):
    # Only the keys used by typed code are modelled; eval.selection etc. are read by scripts.
    gate_eval: GateEvalSettings | None = None
    judge_select: JudgeSelectSettings | None = None
    caption_metrics: CaptionMetricsSettings | None = None
    gate_impact: GateImpactSettings | None = None
    gate_impact_track: GateImpactSettings | None = None  # Stage 1c Part D: same schema, track-gate shortlist
    track_gate: TrackGateSettings | None = None
    qwen_tuning: QwenTuningSettings | None = None
    retrieval: RetrievalSettings | None = None
    retrieval_experiments: RetrievalExperimentsSettings | None = None
    questions: QuestionsSettings | None = None
    harness: HarnessSettings | None = None
    boundary_eval: BoundaryEvalSettings | None = None


# ---------------------------------------------------------------- root


class Settings(BaseSettings):
    paths: PathsSettings
    perception: PerceptionSettings = Field(default_factory=PerceptionSettings)
    windows: WindowsSettings = Field(default_factory=WindowsSettings)
    gate: GateSettings = Field(default_factory=GateSettings)
    eval: EvalSettings = Field(default_factory=EvalSettings)
    captioning: CaptioningSettings | None = None
    judge: JudgeSettings | None = None
    index: IndexSettings | None = None
    models: ModelsSettings = Field(default_factory=ModelsSettings)
    tools: ToolsSettings | None = None
    mcp: McpSettings | None = None
    rag: RagSettings | None = None
    all_captions: AllCaptionsSettings | None = None
    action: ActionSettings | None = None
    agent: AgentSettings | None = None
    langsmith: LangSmithSettings | None = None
    # From .env (no prefix). SecretStr keeps them out of reprs and logs.
    gemini_api_key: SecretStr | None = Field(None, validation_alias="GEMINI_API_KEY")
    anthropic_api_key: SecretStr | None = Field(None, validation_alias="ANTHROPIC_API_KEY")
    postgres_password: SecretStr | None = Field(None, validation_alias="POSTGRES_PASSWORD")
    langsmith_api_key: SecretStr | None = Field(None, validation_alias="LANGSMITH_API_KEY")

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

    @model_validator(mode="after")
    def _mcp(self) -> "Settings":
        if self.mcp is None:
            return self
        if self.mcp.vision not in self.models.vision:
            raise ValueError(f"mcp.vision {self.mcp.vision!r} is not in models.vision {self.models.vision}")
        if self.tools is not None and self.mcp.zoom.frame_budget < self.tools.zoom.max_frames:
            raise ValueError("mcp.zoom.frame_budget must be >= tools.zoom.max_frames (one full zoom)")
        return self


def load_settings(config_path: Path | str | None = None, **overrides) -> Settings:
    """Load settings from the default YAML, or from another YAML file (e.g. in tests)."""
    if config_path is None:
        return Settings(**overrides)

    class _Settings(Settings):
        model_config = SettingsConfigDict(**{**Settings.model_config, "yaml_file": Path(config_path)})

    return _Settings(**overrides)
