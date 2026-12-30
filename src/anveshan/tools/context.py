"""ToolContext: everything a tool needs that the LLM must not choose (Stage 5a, Part A).

One context per question. It holds the database connection, the embedder and reranker, the split, and the
**vision role** (`gemini` or `qwen`). The vision role fixes both the caption set that search reads
(captioning.<role>.tag) and the model zoom_in asks, so "Qwen captions + Gemini zoom" can't happen by
mistake. It also holds the scope (one video for the eval; None = any video, for MCP and the API), the zoom
budget counters, the handle tables and the trace.

Handles: the LLM never sees event keys (`gemini-3.8-flash|W8_S6|Abuse037_x264|12|0`, ~25 tokens that
small models mangle) or track ids. Events are `E1, E2, …` and tracks `T1, T2, …`, numbered per question in
order of first appearance; the same event always gets the same handle within one question. Every look at the footage gets one
too, so an answer can cite what was seen and not only what was read: `Z1, …` (zoom_in), `B1, …` (find_boundaries).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anveshan.config import Settings
from anveshan.tools.errors import ToolUsageError
from anveshan.tools.render import video_name


@dataclass(frozen=True)
class VideoInfo:
    video_id: str
    split: str
    category: str
    duration_s: float


@dataclass
class ToolContext:
    s: Settings
    conn: Any
    split: str
    vision: str
    video_id: str | None = None  # the scope: one video, or None = any video of the split
    embedder: Any = None
    reranker: Any = None
    surface: str = "agent"
    tools: tuple[str, ...] | None = None  # only these of the surface's tools; None = all of them
    vision_client: Any = None  # made on first use (Gemini needs an API key, Qwen a server)
    splits: tuple[str, ...] | None = None  # MCP / API: videos of any of these splits; None = `split` only
    frame_budget: int | None = None  # zoom budget of this context; None = tools.zoom (per question, the eval)
    max_calls: int | None = None
    frames_used: int = 0
    zoom_calls: int = 0
    step: int = 0
    trace: list[dict] = field(default_factory=list)
    _ev: dict[str, str] = field(default_factory=dict)  # event_key -> handle
    _ev_rev: dict[str, str] = field(default_factory=dict)
    _tr: dict[tuple[str, int], str] = field(default_factory=dict)  # (video, track_id) -> handle
    _tr_rev: dict[str, tuple[str, int]] = field(default_factory=dict)
    _looks: dict[str, tuple[str, float, float]] = field(default_factory=dict)  # Z / B handle -> (video, start, end)
    _videos: dict[str, VideoInfo] = field(default_factory=dict)
    _paths: dict[str, Path] | None = None
    _frame_size: dict[str, tuple[int, int]] = field(default_factory=dict)
    _video_sha: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.vision not in self.s.models.vision:
            raise ValueError(f"vision role {self.vision!r} is not in models.vision {self.s.models.vision}")

    # ------------------------------------------------------------ settings shortcuts

    @property
    def caption_tag(self) -> str:
        return getattr(self.s.captioning, self.vision).tag

    @property
    def grid(self) -> str:
        from anveshan.index.build import caption_grid

        return caption_grid(self.s)

    @property
    def model_id(self) -> str:
        """The embedding model whose groups and vectors the tools read."""
        return self.embedder.model_id if self.embedder is not None else self.s.index.default_model

    @property
    def window_set(self) -> str:
        return self.s.tools.window_set

    def client(self):
        if self.vision_client is None:
            from anveshan.caption.clients import make_client

            self.vision_client = make_client(self.vision, self.s)
        return self.vision_client

    # ------------------------------------------------------------ handles

    def event_handle(self, key: str) -> str:
        if key not in self._ev:
            h = f"E{len(self._ev) + 1}"
            self._ev[key], self._ev_rev[h] = h, key
        return self._ev[key]

    def track_handle(self, video_id: str, track_id: int) -> str:
        k = (video_id, int(track_id))
        if k not in self._tr:
            h = f"T{len(self._tr) + 1}"
            self._tr[k], self._tr_rev[h] = h, k
        return self._tr[k]

    def resolve_track(self, handle: str) -> tuple[str, int]:
        h = handle.strip().upper()
        if h not in self._tr_rev:
            known = ", ".join(sorted(self._tr_rev, key=lambda x: int(x[1:]))) or "none yet"
            raise ToolUsageError(f"unknown track {handle!r} (known: {known}); call list_tracks first and use one "
                                 "of its handles")
        return self._tr_rev[h]

    def look_handle(self, kind: str, video_id: str, start: float, end: float) -> str:
        """A new handle for each look, also for a repeated one: kind Z (zoom_in) or B (find_boundaries)."""
        h = f"{kind}{sum(x[0] == kind for x in self._looks) + 1}"
        self._looks[h] = (video_id, start, end)
        return h

    def handles(self) -> dict:
        return {"events": dict(self._ev_rev), "tracks": {h: list(k) for h, k in self._tr_rev.items()},
                "looks": {h: list(x) for h, x in self._looks.items()}}

    # ------------------------------------------------------------ videos

    @property
    def allowed_splits(self) -> tuple[str, ...]:
        return self.splits or (self.split,)

    def video_name(self, video_id: str) -> str:
        return video_name(video_id, self.video_id is not None)

    def video(self, requested: str | None) -> VideoInfo:
        """The video a call is about: the scope's when scoped (another one is a usage error), else the
        requested one, which must be a video of this split."""
        if self.video_id is not None:
            if requested not in (None, "", self.video_id):
                raise ToolUsageError("this question is about one video and any other is out of scope; leave `video` out")
            vid = self.video_id
        else:
            if not requested:
                raise ToolUsageError("say which video: pass video=<video id>")
            vid = requested
        if vid not in self._videos:
            row = self.conn.execute("SELECT split, category, duration_s FROM videos WHERE video_id = %s",
                                    (vid,)).fetchone()
            if row is None or row[0] not in self.allowed_splits:
                where = "the indexed videos" if self.splits else f"the {self.split} index"
                raise ToolUsageError(f"no video {self._quoted(vid)} in {where}")
            self._videos[vid] = VideoInfo(vid, row[0], row[1], float(row[2]))
        return self._videos[vid]

    def _quoted(self, video_id: str) -> str:
        return self.video_name(video_id) if self.video_id is not None else repr(video_id)

    def video_path(self, video_id: str) -> Path:
        if self._paths is None:
            from anveshan.ingest.videos import load_videos

            self._paths = {e.video_id: e.path for sp in self.allowed_splits for e in load_videos(self.s, sp)}
        if video_id not in self._paths:
            where = "the video lists" if self.splits else f"the {self.split} list"
            raise ToolUsageError(f"no video file for {self._quoted(video_id)} in {where}")
        return self._paths[video_id]

    def perception_dir(self, video_id: str) -> Path:
        from anveshan.ingest.runlog import video_dir

        return video_dir(self.s, video_id, self.s.captioning.windows_from)

    def frame_size(self, video_id: str) -> tuple[int, int]:
        """(width, height) of the source video, from its Stage 1 meta.json."""
        if video_id not in self._frame_size:
            meta = json.loads((self.perception_dir(video_id) / "meta.json").read_text())
            self._frame_size[video_id] = (int(meta["width"]), int(meta["height"]))
        return self._frame_size[video_id]

    def video_sha(self, video_id: str) -> str:
        if video_id not in self._video_sha:
            from anveshan.caption.clips import file_sha256

            self._video_sha[video_id] = file_sha256(self.video_path(video_id))
        return self._video_sha[video_id]

    # ------------------------------------------------------------ look budget (zoom_in and find_boundaries)

    @property
    def zoom_frame_budget(self) -> int:
        return self.s.tools.zoom.frame_budget if self.frame_budget is None else self.frame_budget

    @property
    def zoom_max_calls(self) -> int:
        return self.s.tools.zoom.max_calls if self.max_calls is None else self.max_calls

    @property
    def frames_left(self) -> int:
        return self.zoom_frame_budget - self.frames_used

    @property
    def calls_left(self) -> int:
        return self.zoom_max_calls - self.zoom_calls

    @property
    def budget_spent_hint(self) -> str:
        """What to do once the look budget is spent: a planner answers; over MCP a person can start a new session."""
        if self.surface == "mcp":
            return "start a new session to reset it, or answer from what you have"
        return "answer from what you have"


def open_context(s: Settings, *, split: str, vision: str, video_id: str | None = None, surface: str = "agent",
                 conn=None, rerank: bool | None = None, embedder=None, splits: tuple[str, ...] | None = None,
                 frame_budget: int | None = None, max_calls: int | None = None) -> ToolContext:
    """A context with a database connection, the cached default embedder and the default reranker.

    `splits`, `frame_budget` and `max_calls` are for MCP / API sessions; the eval leaves them out."""
    from anveshan.index import db
    from anveshan.index.embed import CachedEmbedder, make_embedder
    from anveshan.index.rerank import default_reranker

    conn = conn or db.connect(s)
    emb = embedder or CachedEmbedder(make_embedder(s), conn)
    ctx = ToolContext(s, conn, split, vision, video_id, emb, default_reranker(s, conn, rerank), surface,
                      splits=splits, frame_budget=frame_budget, max_calls=max_calls)
    if video_id is not None:
        ctx.video(video_id)  # fail now, not on the first call, if the scope is wrong
    return ctx
