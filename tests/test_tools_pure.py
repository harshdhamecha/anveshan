"""Stage 5a tools: pure functions and the dispatcher (no database, no models)."""

import asyncio
import json
from pathlib import Path

import pytest
from google.genai import types as T
from pydantic import BaseModel

from anveshan.config import load_settings
from anveshan.tools import registry
from anveshan.tools.context import ToolContext
from anveshan.tools.errors import InfraError, ToolUsageError
from anveshan.tools.frames import budget_line, fits, frames_for
from anveshan.tools.registry import ToolSpec, call_tool, tool_schemas
from anveshan.tools.search import SearchHitOut, SearchResult
from anveshan.tools.timeline import (
    GridWindow,
    Stretch,
    TimelineEvent,
    TimelineGap,
    TimelineResult,
    coverage,
)
from anveshan.tools.tracks import (
    TrackInfo,
    TrackLine,
    TracksResult,
    edge,
    end_kind,
    join_chains,
    start_kind,
)
from anveshan.tools.zoom import (
    ZoomParams,
    ZoomResult,
    pad_box,
    parse_region,
    plan_span,
    region_box,
)

S = load_settings()
SNAPSHOT = Path(__file__).with_name("snapshots") / f"tool_schemas_v{S.tools.prompt_version}.json"


# ---------------------------------------------------------------- frames and budget


def test_frames_table():
    assert [frames_for(x, 32, 5) for x in (2, 4, 8, 16)] == [10, 20, 32, 32]


@pytest.mark.parametrize("left", range(0, 130, 7))
@pytest.mark.parametrize("calls", [0, 1, 2, 4])
def test_fits_matches_what_the_budget_allows(left, calls):
    for span_s, n in fits(left, calls, 32, 5):
        cost = frames_for(span_s, 32, 5)
        assert n * cost <= left and n <= calls  # n zooms really fit
        assert (n + 1) * cost > left or n + 1 > calls  # and one more doesn't


def test_budget_line_text():
    assert budget_line(64, 3, 32, 5, 2) == "frames left: 64 → fits 2 looks of 16 s, 2 of 8 s, or 3 of 4 s; look calls left: 3"
    assert "used up" in budget_line(5, 3, 32, 5, 2)
    assert "used up" in budget_line(96, 0, 32, 5, 2)
    assert budget_line(96, 0, 32, 5, 2, "start a new session").endswith("used up; start a new session")


# ---------------------------------------------------------------- coverage


GRID = [GridWindow(i, 6.0 * i, min(6.0 * i + 8, 40.0)) for i in range(7)]  # 0-8, 6-14, ..., 36-40


def test_coverage_dev_and_test_style_agree():
    """A gated-out window is a stored row with gate_kept = false on dev, a missing row on test: same gaps."""
    kept = {0: ("ok", True), 1: ("ok", True), 4: ("ok", True), 5: ("failed", True), 6: ("ok", True)}
    dev = {**kept, 2: ("ok", False), 3: ("ok", False)}
    events = {0, 4}
    a = coverage(GRID, dev, events, 0.0, 40.0)
    assert a == coverage(GRID, kept, events, 0.0, 40.0)
    assert a == [Stretch(0.0, 8.0, "events"), Stretch(8.0, 14.0, "nothing"), Stretch(14.0, 24.0, "gate"),
                 Stretch(24.0, 32.0, "events"), Stretch(32.0, 36.0, "failed"), Stretch(36.0, 40.0, "nothing")]


def test_coverage_single_skipped_window_leaves_a_hole():
    """Windows overlap by only 2 s, so one skipped 8 s window leaves 4 s nobody looked at."""
    stored = {i: ("ok", i != 3) for i in range(7)}
    assert coverage(GRID, stored, set(), 0.0, 40.0) == [
        Stretch(0.0, 20.0, "nothing"), Stretch(20.0, 24.0, "gate"), Stretch(24.0, 40.0, "nothing")]


def test_coverage_cuts_at_the_range():
    stored = {i: ("ok", True) for i in range(7)}
    assert coverage(GRID, stored, {2}, 13.0, 15.0) == [Stretch(13.0, 15.0, "events")]


# ---------------------------------------------------------------- tracks


def tr(tid, a, b, fb, lb, cls="person"):
    return TrackInfo(tid, cls, a, b, fb, lb)


def test_edges_and_kinds():
    w, h = 320, 240
    assert edge((0, 100, 30, 200), w, h, 0.05) == "left"
    assert edge((300, 10, 319, 50), w, h, 0.05) == "right"  # right margin 1 px < top margin 10 px
    assert edge((100, 100, 150, 200), w, h, 0.05) is None
    t1 = tr(1, 5.0, 9.0, (0, 100, 30, 200), (150, 100, 180, 200))
    assert start_kind(t1, w, h, 0.05, 0.2) == "entered (left edge)"
    assert end_kind(t1, w, h, 0.05, 60.0, 0.2) == "lost mid-frame"
    t2 = tr(2, 0.2, 59.8, (150, 100, 180, 200), (300, 100, 320, 200))
    assert start_kind(t2, w, h, 0.05, 0.2) == "present from the start of the video"
    assert end_kind(t2, w, h, 0.05, 60.0, 0.2) == "still present at the end of the video"


def test_join_chains():
    w, h = 320, 240
    a = tr(1, 0.0, 4.0, (10, 10, 30, 60), (100, 100, 130, 180))
    b = tr(2, 4.8, 9.0, (102, 102, 132, 182), (200, 100, 230, 180))  # starts 0.8 s later, same place: joined
    c = tr(3, 9.6, 12.0, (300, 10, 319, 60), (300, 10, 319, 60))  # soon after b, but far away: not joined
    d = tr(4, 4.9, 6.0, (101, 101, 131, 181), (101, 101, 131, 181), cls="car")  # other class: not joined
    e = tr(5, 3.0, 8.0, (100, 100, 130, 180), (100, 100, 130, 180))  # overlaps a in time: not a successor
    chains = join_chains([a, b, c, d, e], w, h, 1.5, 0.1)
    assert [[x.track_id for x in ch] for ch in chains] == [[1, 2], [5], [4], [3]]


# ---------------------------------------------------------------- zoom spans and regions


P = ZoomParams.from_settings(S, "gemini")


def test_plan_span():
    assert plan_span(10.0, 11.0, 60.0, P)[:2] == (9.5, 11.5)  # widened around the centre
    assert plan_span(0.0, 0.5, 60.0, P)[:2] == (0.0, 2.0)  # ... inside the video
    assert plan_span(59.5, 61.0, 60.0, P)[:2] == (58.0, 60.0)
    with pytest.raises(ToolUsageError, match="16 s at most"):
        plan_span(0.0, 20.0, 60.0, P)
    with pytest.raises(ToolUsageError, match="past the end"):
        plan_span(61.0, 62.0, 60.0, P)
    with pytest.raises(ToolUsageError, match="later than"):
        plan_span(5.0, 5.0, 60.0, P)


def test_regions():
    assert region_box("left", 320, 240) == (0, 0, 107, 240)
    assert region_box("bottom", 320, 240) == (0, 160, 320, 240)
    assert pad_box((100, 100, 130, 180), 320, 240, 0.1) == (68, 68, 162, 212)
    assert pad_box((0, 0, 30, 30), 320, 240, 0.1) == (0, 0, 62, 62)
    assert parse_region(None) == ("default", None)
    assert parse_region("Whole") == ("whole", None)
    assert parse_region("Center") == ("third", "centre")
    assert parse_region("t3") == ("track", "T3")
    with pytest.raises(ToolUsageError, match="not one of"):
        parse_region("upper left")


# ---------------------------------------------------------------- schemas


def test_schemas_snapshot_and_scope():
    got = {"openai_scoped": tool_schemas(S, surface="agent", scoped=True),
           "openai_unscoped_mcp": tool_schemas(S, surface="mcp", scoped=False),
           "gemini_scoped": tool_schemas(S, surface="agent", scoped=True, fmt="gemini")}
    assert [x["function"]["name"] for x in got["openai_scoped"]] == [
        "search_events", "get_timeline", "zoom_in", "list_tracks"]
    assert "cut_clip" in [x["function"]["name"] for x in got["openai_unscoped_mcp"]]
    for x in got["openai_scoped"]:
        assert "video" not in x["function"]["parameters"]["properties"]
    for x in got["openai_unscoped_mcp"]:
        assert "video" in x["function"]["parameters"]["properties"]
    for d in got["gemini_scoped"]:
        T.FunctionDeclaration(**d)  # google-genai accepts it
    text = json.dumps(got, indent=1, ensure_ascii=False)
    assert "{" not in "".join(x["function"]["description"] for x in got["openai_scoped"])  # placeholders filled
    if not SNAPSHOT.exists():  # first run writes it; review the diff like any prompt change
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(text + "\n")
    assert text + "\n" == SNAPSHOT.read_text(), "tool schemas changed: this is a prompt change (new tools_v<N>)"


def test_schema_types_are_flat():
    for x in tool_schemas(S, surface="mcp", scoped=False):
        for name, prop in x["function"]["parameters"]["properties"].items():
            assert prop["type"] in ("string", "number", "integer"), name
            assert set(prop) <= {"type", "description", "enum"}


# ---------------------------------------------------------------- golden renders


def test_render_search():
    r = SearchResult(query="a man hits a woman", video_id="V1", after=10.0, before=None, k=2, notes=[],
                     show_score=False, hits=[
                         SearchHitOut(handle="E1", event_key="k1", video_id="V1", start_s=30.0, end_s=38.0, phase="early",
                                      text="a man in black pushes a woman, by the door", objects=["door"], anomaly=True,
                                      n_repeats=1, similarity=0.7, rerank_score=0.9)])
    assert r.render() == ('search "a man hits a woman" in V1 (window ends after 10.0 s): 1 result, best first\n'
                          "E1  30.0–38.0 s (early)  a man in black pushes a woman, by the door; objects: door  "
                          "[anomaly]  (+1 repeat)")
    assert r.model_copy(update={"show_score": True}).render().endswith("[rel 0.90]")
    assert "no captioned events" in r.model_copy(update={"hits": []}).render()


def test_render_timeline_with_gap_and_truncation():
    ev = [TimelineEvent(handle=f"E{i}", event_key=f"k{i}", window_idx=i, start_s=6.0 * i, end_s=6.0 * i + 8,
                        phase="middle", text=f"event {i}", objects=[], anomaly=False, n_repeats=0) for i in (0, 1)]
    r = TimelineResult(video_id="V1", duration_s=40.0, from_s=0.0, to_s=40.0, notes=[], n_events_total=3, events=ev,
                       gaps=[TimelineGap(start_s=0.0, end_s=0.0001, kind="gate")][:0] + [
                           TimelineGap(start_s=14.0, end_s=24.0, kind="gate")])
    assert r.render() == ("timeline V1 0.0–40.0 s (video is 40.0 s long): 3 events, showing the first 2\n"
                          "E0  0.0–8.0 s (middle)  event 0\n"
                          "E1  6.0–14.0 s (middle)  event 1\n"
                          "14.0–24.0 s  [not captioned: no activity detected]\n"
                          "1 more events after 6.0 s are left out: call again with from_s=6.0 for the rest, or narrow "
                          "the range")


def test_render_tracks_and_zoom():
    tl = TrackLine(handles=["T1", "T2"], track_ids=[4, 9], class_name="person", first_t=3.0, last_t=9.0,
                   start_pos="left", end_pos="right", start_kind="entered (left edge)", end_kind="exited (right edge)",
                   gaps_s=[0.8])
    r = TracksResult(video_id="V1", from_s=0.0, to_s=20.0, kind="person", notes=[], n_total=1, tracks=[tl])
    assert r.render() == ("person tracks in V1 0.0–20.0 s: 1\n"
                          "T1+T2    person     3.0–9.0 s  possibly the same (2 parts, 1 gap of 0.8 s); "
                          "entered (left edge) (left) → exited (right edge) (right)")
    z = ZoomResult(handle="Z1", video_id="V1", from_s=10, to_s=11, start_s=9.5, end_s=11.5, region="whole frame", n_frames=10,
                   answer="yes", evidence="a man pockets a phone", phase="late", notes=["note: widened"],
                   budget="frames left: 86 → …", clip_path=None, usage={})
    assert z.render() == ("note: widened\nZ1  zoom V1 9.5–11.5 s, whole frame, 10 frames: yes (late)\n"
                          "evidence: a man pockets a phone\nframes left: 86 → …")


# ---------------------------------------------------------------- dispatcher and error kinds


class _Args(BaseModel):
    model_config = {"extra": "forbid"}
    x: int


class _Res(BaseModel):
    v: int

    def render(self, scoped=False):
        return f"v={self.v}"


async def _fn(ctx, a):
    if a.x == 1:
        raise ToolUsageError("x=1 is not allowed; use 2")
    if a.x == 2:
        raise ConnectionError("server gone")
    return _Res(v=a.x)


class _Conn:
    def execute(self, *a, **k):
        raise AssertionError("no database in this test")


def test_error_kinds(monkeypatch):
    monkeypatch.setattr(registry, "tools_for", lambda surface, names=None: [ToolSpec("fake", _Args, _fn, frozenset({"agent"}))])
    ctx = ToolContext(S, _Conn(), "dev", "gemini")
    ok = asyncio.run(call_tool(ctx, "fake", {"x": 5}))
    assert (ok.text, ok.error_kind) == ("v=5", None)
    use = asyncio.run(call_tool(ctx, "fake", {"x": 1}))
    assert use.text == "error: x=1 is not allowed; use 2" and use.error_kind == "usage"
    bad = asyncio.run(call_tool(ctx, "fake", {"y": 1}))
    assert bad.error_kind == "usage" and "x is required" in bad.text and "y is not an argument" in bad.text
    with pytest.raises(InfraError, match="server gone"):
        asyncio.run(call_tool(ctx, "fake", {"x": 2}))
    assert [r["error_kind"] for r in ctx.trace] == [None, "usage", "usage", "infra"]
    assert ctx.trace[-1]["rendered"] is None  # never rendered to the LLM
    assert all(r["tools_prompt_version"] == S.tools.prompt_version for r in ctx.trace)
