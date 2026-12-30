"""Stage 5a: zoom_in with a fake vision client, and cut_clip with ffmpeg, on a synthetic video."""

import asyncio
import json
import shutil

import av
import numpy as np
import polars as pl
import pytest

from anveshan.caption.clients import RawResponse
from anveshan.caption.clips import encode_frames
from anveshan.config import load_settings
from anveshan.tools.context import ToolContext, VideoInfo
from anveshan.tools.registry import call_tool
from anveshan.tools.zoom import sample_span

SRC_FPS = 10
DURATION = 30.0
W, H = 320, 240


def level(i: int) -> int:
    return (6 * i) % 240


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """30 s at 10 fps; frame i has gray level level(i), 6 apart for neighbours, so a frame tells its index
    despite the small colour shift of the YUV round trip."""
    path = tmp_path_factory.mktemp("vid") / "synth.mp4"
    frames = [np.full((H, W, 3), level(i), np.uint8) for i in range(int(DURATION * SRC_FPS))]
    encode_frames(frames, SRC_FPS, path, crf=0)
    return path


class FakeVision:
    def __init__(self, tag, model_id, answer="yes"):
        self.tag, self.model_id, self.calls, self.answer = tag, model_id, [], answer

    def request_settings(self):
        return {"model": self.model_id}

    async def ask_video(self, clip, system, user, schema, fps, *, max_tokens=None, name="caption",
                        media_resolution=None):
        self.calls.append({"fps": fps, "user": user, "schema": schema, "media_resolution": media_resolution,
                           "clip": clip, "max_tokens": max_tokens})
        text = (json.dumps({"evidence": "a man", "answer": self.answer, "phase": "late"})
                if self.answer != "bad" else "{not json")
        return RawResponse(text=text, prompt_tokens=1000, output_tokens=50, latency_s=0.1)


class FakeConn:
    def execute(self, sql, params=None):
        raise AssertionError(f"unexpected query {sql}")


def make_ctx(tmp_path, video, vision="gemini", answer="yes"):
    s = load_settings()
    s = s.model_copy(update={"paths": s.paths.model_copy(update={"zoom_cache": tmp_path / "zoom",
                                                                   "evidence_clips": tmp_path / "clips"})})
    ctx = ToolContext(s, FakeConn(), "dev", vision, video_id="V1")
    ctx._videos["V1"] = VideoInfo("V1", "dev", "Test", DURATION)
    ctx._paths = {"V1": video}
    ctx._frame_size["V1"] = (W, H)
    ctx._video_sha["V1"] = "f" * 64
    ctx.vision_client = FakeVision(getattr(s.captioning, vision).tag, "fake-model", answer)
    pdir = tmp_path / "perception"
    pdir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"t": [5.0, 5.2, 5.4, 20.0], "track_id": [7, 7, 7, 8], "class_name": ["person"] * 4,
                  "conf": [0.9] * 4, "x1": [100.0, 110.0, 120.0, 0.0], "y1": [50.0, 50.0, 50.0, 0.0],
                  "x2": [130.0, 140.0, 150.0, 10.0], "y2": [150.0, 150.0, 150.0, 10.0]}
                 ).write_parquet(pdir / "detections.parquet")
    ctx.perception_dir = lambda v: pdir
    return ctx


def zoom(ctx, **a):
    return asyncio.run(call_tool(ctx, "zoom_in", {"question": "Does a man run?", **a}))


def test_sample_span_picks_the_middle_of_each_slice(video):
    imgs, times = sample_span(video, 4.0, 8.0, 4)  # slice middles 4.5, 5.5, 6.5, 7.5
    assert times == pytest.approx([4.5, 5.5, 6.5, 7.5], abs=0.051)
    assert [round(im.mean()) for im in imgs] == pytest.approx([level(i) for i in (45, 55, 65, 75)], abs=3)


def test_gemini_zoom_frames_rate_and_widening(tmp_path, video):
    ctx = make_ctx(tmp_path, video)
    out = zoom(ctx, from_s=10.0, to_s=11.0)
    r = out.result
    assert out.error_kind is None and (r.start_s, r.end_s, r.n_frames) == (9.5, 11.5, 10)
    assert "widened" in out.text and "yes (late)" in out.text
    call = ctx.vision_client.calls[0]
    assert call["fps"] == pytest.approx(5.0)  # Gemini: playback rate = sampling rate, all frames kept
    assert call["media_resolution"] == ctx.s.tools.zoom.gemini_media_resolution
    with av.open(r.clip_path) as c:
        st = c.streams.video[0]
        assert (st.codec_context.width, st.codec_context.height) == (W, H)  # gemini upscale 1
        assert sum(1 for _ in c.decode(st)) == 10
    assert ctx.frames_used == 10 and ctx.zoom_calls == 1
    assert r.usage["cost_usd"] > 0 and r.usage["cached"] is False


def test_qwen_zoom_plays_at_the_server_rate_and_upscales(tmp_path, video):
    ctx = make_ctx(tmp_path, video, vision="qwen")
    out = zoom(ctx, from_s=2.0, to_s=6.0, region="whole")
    assert out.result.n_frames == 20
    assert ctx.vision_client.calls[0]["fps"] == ctx.s.captioning.qwen.server_video_fps
    meta = json.loads(next((tmp_path / "zoom" / "clips" / "V1").glob("*.json")).read_text())
    assert meta["time_stretch"] == pytest.approx(5.0 / 2.0)
    assert (meta["width"], meta["height"]) == (2 * W, 2 * H)
    assert out.result.usage["cost_usd"] == 0.0


def test_cache_hit_charges_frames_but_costs_nothing(tmp_path, video):
    ctx = make_ctx(tmp_path, video)
    zoom(ctx, from_s=10.0, to_s=18.0)
    again = zoom(ctx, from_s=10.0, to_s=18.0)
    assert len(ctx.vision_client.calls) == 1
    assert again.result.usage == {"tokens_in": 1000, "tokens_out": 50, "cost_usd": 0.0, "cached": True,
                                  "latency_s": 0.0}
    assert ctx.frames_used == 64 and ctx.zoom_calls == 2
    assert ctx.trace[-1]["cached"] is True and ctx.trace[-1]["cost_usd"] == 0.0


def test_budget_and_call_cap(tmp_path, video):
    ctx = make_ctx(tmp_path, video)
    for a in (0, 2, 4):
        assert zoom(ctx, from_s=float(a * 4), to_s=float(a * 4 + 8)).error_kind is None  # 3 x 32 = 96
    out = zoom(ctx, from_s=20.0, to_s=22.0)
    assert out.error_kind == "usage" and "look needs 10 frames but only 0 are left" in out.text
    assert "the look budget is used up" in ctx.trace[-2]["rendered"]
    ctx2 = make_ctx(tmp_path / "b", video)
    ctx2.zoom_calls = ctx2.s.tools.zoom.max_calls
    assert "budget is used up" in zoom(ctx2, from_s=1.0, to_s=3.0).text


def test_per_context_budget_overrides_the_eval_budget(tmp_path, video):
    """MCP sessions (decision 0018) carry their own budget; a context without one keeps tools.zoom's."""
    ctx = make_ctx(tmp_path, video)
    ctx.surface, ctx.frame_budget, ctx.max_calls = "mcp", 1600, 50
    for i in range(4):  # 4 calls would end the eval's budget (96 frames, 4 calls); a session has 50
        assert zoom(ctx, from_s=float(i * 2), to_s=float(i * 2 + 8)).error_kind is None
    assert (ctx.frames_left, ctx.calls_left) == (1600 - 4 * 32, 46)
    ctx.zoom_calls = 50
    out = zoom(ctx, from_s=1.0, to_s=3.0)
    assert out.error_kind == "usage" and "(50 of 50 calls); start a new session to reset it" in out.text
    plain = make_ctx(tmp_path / "b", video)
    assert (plain.frames_left, plain.calls_left) == (plain.s.tools.zoom.frame_budget, plain.s.tools.zoom.max_calls)
    plain.zoom_calls = plain.s.tools.zoom.max_calls
    assert zoom(plain, from_s=1.0, to_s=3.0).text.endswith("calls); answer from what you have")


def test_too_long_span_and_region_crops(tmp_path, video):
    ctx = make_ctx(tmp_path, video)
    assert "16 s at most" in zoom(ctx, from_s=0.0, to_s=20.0).text
    assert ctx.frames_used == 0
    ctx.track_handle("V1", 7)  # T1
    out = zoom(ctx, from_s=4.0, to_s=6.0, region="T1")
    assert out.error_kind is None and out.result.region == "the area of T1 (person)"
    # union of T1's boxes (100,50)-(150,150), padded by 0.1 * 320 = 32 px, enlarged to 640 px long side
    meta = json.loads(next((tmp_path / "zoom" / "clips" / "V1").glob("*.json")).read_text())
    assert meta["clip_inputs"]["box"] == [68, 18, 182, 182]
    assert max(meta["width"], meta["height"]) == 640
    assert "cropped to the area of T1" in ctx.vision_client.calls[-1]["user"]
    ctx.track_handle("V1", 8)  # T2 is seen at 20.0 s only
    assert "not visible" in zoom(ctx, from_s=4.0, to_s=6.0, region="T2").text
    left = zoom(ctx, from_s=4.0, to_s=6.0, region="left")
    assert left.result.region == "the left third"


def with_look_again(ctx):
    z = ctx.s.tools.zoom.model_copy(update={"look_again": True})
    ctx.s = ctx.s.model_copy(update={"tools": ctx.s.tools.model_copy(update={"zoom": z})})
    return ctx


def test_look_again_is_off_by_default(tmp_path, video):
    assert "note:" not in zoom(make_ctx(tmp_path, video, answer="unclear"), from_s=4.0, to_s=14.0).text


def test_a_look_that_does_not_say_yes_tells_what_it_missed(tmp_path, video):
    def notes(answer, **a):
        return zoom(with_look_again(make_ctx(tmp_path / answer, video, answer=answer)), **a).result.look_again

    assert notes("yes", from_s=4.0, to_s=14.0) == []
    crop = "note: this look saw only 24% of the picture (the area where people are)"  # box 114 x 164 of 320 x 240
    assert notes("no", from_s=4.0, to_s=6.0) == [crop + "; region whole shows all of it"]
    assert notes("no", from_s=4.0, to_s=6.0, region="whole") == []
    assert notes("unclear", from_s=4.0, to_s=14.0) == [
        crop + "; region whole shows all of it",
        "note: unclear is not a no; this look had 3.2 frames per second, one of 6.4 s or less has 5"]
    assert notes("unclear", from_s=4.0, to_s=6.0, region="whole") == ["note: unclear is not a no"]  # already the closest look


def test_no_other_look_is_suggested_once_the_budget_is_spent(tmp_path, video):
    ctx = with_look_again(make_ctx(tmp_path, video, answer="unclear"))
    ctx.zoom_calls = ctx.zoom_max_calls - 1
    text = zoom(ctx, from_s=4.0, to_s=14.0).text
    assert "24% of the picture (the area where people are)\n" in text and "unclear is not a no\n" in text
    assert "region whole" not in text and "or less has" not in text


def test_default_region_is_the_people_area(tmp_path, video):
    ctx = make_ctx(tmp_path, video)
    assert ctx.s.tools.zoom.default_region == "people"
    out = zoom(ctx, from_s=4.0, to_s=6.0)  # T1 (person) is seen here
    assert out.result.region == "the area where people are"
    assert zoom(ctx, from_s=4.0, to_s=6.0, region="whole").result.region == "whole frame"
    assert zoom(ctx, from_s=10.0, to_s=14.0).result.region == "whole frame"  # no person tracked


def test_invalid_output_twice_is_a_model_error_and_not_charged(tmp_path, video):
    ctx = make_ctx(tmp_path, video, answer="bad")
    out = zoom(ctx, from_s=1.0, to_s=3.0)
    assert out.error_kind == "model_output" and "No frames or calls were taken" in out.text
    assert len(ctx.vision_client.calls) == 2 and ctx.frames_used == 0 and ctx.zoom_calls == 0
    rec = ctx.trace[-1]  # the budget is spared, but both attempts were paid for
    g = ctx.s.captioning.gemini
    assert (rec["tokens_in"], rec["tokens_out"], rec["cached"]) == (2000, 100, False)
    assert rec["cost_usd"] == pytest.approx((2000 * g.price_input_per_mtok + 100 * g.price_output_per_mtok) / 1e6)


@pytest.mark.parametrize("vision", ["gemini", "qwen"])
def test_output_cap_is_per_vision_model(tmp_path, video, vision):
    ctx = make_ctx(tmp_path, video, vision=vision)
    zoom(ctx, from_s=2.0, to_s=6.0)
    assert ctx.vision_client.calls[0]["max_tokens"] == ctx.s.tools.zoom.max_tokens[vision]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_cut_clip(tmp_path, video):
    ctx = make_ctx(tmp_path, video)
    ctx.surface = "mcp"
    out = asyncio.run(call_tool(ctx, "cut_clip", {"from_s": 5.0, "to_s": 7.0}))
    r = out.result
    assert out.error_kind is None and (r.start_s, r.end_s) == (4.0, 8.0)  # 1 s padding each side
    assert abs(r.duration_s - 4.0) <= 1 / SRC_FPS + 1e-6
    with av.open(r.path) as c:
        st = c.streams.video[0]
        assert st.codec_context.name == "h264" and st.codec_context.pix_fmt == "yuv420p"
        first = next(c.decode(st)).to_ndarray(format="bgr24")
    assert abs(first.mean() - level(40)) <= 3  # starts on the frame at 4.0 s, not an earlier keyframe
    mtime = (tmp_path / "clips" / "V1" / "4.000_8.000.mp4").stat().st_mtime_ns
    again = asyncio.run(call_tool(ctx, "cut_clip", {"from_s": 5.0, "to_s": 7.0}))
    assert again.result.reused and (tmp_path / "clips" / "V1" / "4.000_8.000.mp4").stat().st_mtime_ns == mtime
    ctx.surface = "agent"
    assert "unknown tool" in asyncio.run(call_tool(ctx, "cut_clip", {"from_s": 5.0, "to_s": 7.0})).text
