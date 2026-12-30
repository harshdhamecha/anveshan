"""Stage 7b Part C: find_boundaries with a fake vision model, the action text, and the look rules."""

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import SecretStr

from anveshan.agent.action import action_text, parse_action
from anveshan.agent.timing import ranges, refine
from anveshan.caption.clients import GeminiClient, RawResponse
from anveshan.config import load_settings
from anveshan.eval import boundary_eval as E
from anveshan.tools import boundaries as B
from anveshan.tools.registry import call_tool
from tests.test_tools_media import DURATION, H, W, make_ctx, video, zoom  # noqa: F401 - fixture

S = load_settings()
CFG = S.tools.boundaries


def said(visible="yes", first=3, last=15, evidence="a man crouches"):
    return json.dumps({"evidence": evidence, "visible": visible, "first_frame": first, "last_frame": last})


class Vision:
    tag, model_id = "fake-tag", "fake-model"

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def request_settings(self):
        return {"model": self.model_id}

    async def _reply(self, system, user, media):
        self.sent.append({"system": system, "user": user, "media": media})
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return RawResponse(text=text, prompt_tokens=1000, output_tokens=50, latency_s=0.1)

    async def ask_video(self, clip, system, user, schema, fps, **kw):
        return await self._reply(system, user, clip)

    async def ask_images(self, images, system, user, schema, **kw):
        return await self._reply(system, user, images)

    async def ask_text(self, system, user, schema, **kw):
        return await self._reply(system, user, None)


def context(tmp_path, path, *replies, **cfg):
    ctx = make_ctx(tmp_path, path)
    ctx.surface = "trial"
    b = ctx.s.tools.boundaries.model_copy(update=cfg)
    ctx.s = ctx.s.model_copy(update={"tools": ctx.s.tools.model_copy(update={"boundaries": b})})
    ctx.vision_client = Vision(*(replies or [said()]))
    return ctx


def find(ctx, a, z, action="the man crouches in the corner"):
    return asyncio.run(call_tool(ctx, "find_boundaries", {"from_s": a, "to_s": z, "action": action}))


# ---------------------------------------------------------------- arithmetic and the reply


@pytest.mark.parametrize(("first", "last", "want"), [
    (3, 15, (2.25, 16.875)), (7, 7, (6.75, 7.875)), (1, 1, (0, 1.125)), (32, 32, (34.875, 36)), (1, 32, (0, 36))])
def test_frames_to_times(first, last, want):
    assert B.frames_to_times(0, 36, 32, first, last) == pytest.approx(want)


@pytest.mark.parametrize("x", [0.0, 5.0, 17.3, 35.9, 36.0])
def test_a_time_falls_in_its_own_frame(x):
    a, z = B.frames_to_times(0, 36, 32, k := B.frame_of(x, 0, 36, 32), k)
    assert a - 1e-9 <= x <= z + 1e-9


@pytest.mark.parametrize(("text", "why"), [
    (said(first=None, last=None), "missing"), (said(last=None), "missing"), (said("no"), "were given"),
    (said("unclear", 1, None), "were given"), (said(first=9, last=4), "not in order"), (said(last=33), "within 1 to 32"),
    (said(first=0), "within 1 to 32")])
def test_replies_that_contradict_themselves_are_refused(text, why):
    with pytest.raises(ValueError, match=why):
        B.parse_reply(text, 32)


def test_good_replies():
    assert B.parse_reply(said(last=32), 32).last_frame == 32
    assert B.parse_reply(said("no", None, None), 32).visible == "no"


# ---------------------------------------------------------------- the tool


def test_the_rendered_result(tmp_path, video):  # noqa: F811
    ctx = context(tmp_path, video)
    out = find(ctx, 4.0, 20.0)  # 16 s, 32 frames: 0.5 s each
    assert out.text == ('B1  4.0–20.0 s, whole frame, 32 frames: "the man crouches in the corner"\n'
                        "seen from 5.0 to 11.5 s (precise to about 0.5 s)\nevidence: a man crouches\n"
                        "frames left: 64 → fits 2 looks of 16 s, 2 of 8 s, or 3 of 4 s; look calls left: 3")
    assert find(ctx, 4.0, 8.0).text.startswith("B2  ")


@pytest.mark.parametrize("visible", ["no", "unclear"])
def test_no_times_when_it_is_not_seen(tmp_path, video, visible):  # noqa: F811
    out = find(context(tmp_path, video, said(visible, None, None)), 4.0, 20.0)
    assert out.result.seen_from_s is None and "seen from" not in out.text and "going on" not in out.text


def test_a_cut_off_action_is_noted_but_not_at_the_ends_of_the_video(tmp_path, video):  # noqa: F811
    whole = said(first=1, last=32)
    inside = find(context(tmp_path, video, whole), 4.0, 20.0)
    assert "already going on at 4.0 s; look earlier" in inside.text and "still going on at 20.0 s; look later" in inside.text
    at_start = find(context(tmp_path, video, whole), 0.0, 20.0)
    assert not at_start.result.starts_before and at_start.result.ends_after
    at_end = find(context(tmp_path, video, whole), 4.0, 35.0)
    assert at_end.result.end_s == DURATION and at_end.result.starts_before and not at_end.result.ends_after
    assert "clamped" in at_end.text


def test_ranges_too_long_or_too_short(tmp_path, video):  # noqa: F811
    ctx = context(tmp_path, video, max_span_s=20.0)
    out = find(ctx, 0.0, 25.0)
    assert out.error_kind == "usage" and "find_boundaries looks at 20 s at most" in out.text and "separately" in out.text
    ctx.vision_client = Vision(said(last=10))
    r = find(ctx, 10.0, 11.0).result
    assert (r.start_s, r.end_s, r.n_frames) == (9.5, 11.5, 10)


def test_an_invalid_reply_is_retried_once_then_an_error_that_costs_no_budget(tmp_path, video):  # noqa: F811
    ctx = context(tmp_path, video, said(last=99), said())
    assert find(ctx, 4.0, 20.0).error_kind is None and len(ctx.vision_client.sent) == 2
    ctx = context(tmp_path / "b", video, said("no"))
    out = find(ctx, 4.0, 20.0)
    assert out.error_kind == "model_output" and (ctx.frames_used, ctx.zoom_calls) == (0, 0)
    assert ctx.trace[-1]["cost_usd"] > 0 and ctx.trace[-1]["tokens_in"] == 2000


def test_the_budget_is_shared_with_zoom_and_a_cached_look_is_charged(tmp_path, video):  # noqa: F811
    ctx = context(tmp_path, video)
    find(ctx, 4.0, 20.0)
    again = find(ctx, 4.0, 20.0)
    assert again.result.usage["cached"] and again.result.usage["cost_usd"] == 0 and len(ctx.vision_client.sent) == 1
    assert (ctx.frames_left, ctx.calls_left) == (32, 2)
    ctx.vision_client = Vision(json.dumps({"evidence": "x", "answer": "yes", "phase": "late"}))
    assert zoom(ctx, from_s=1.0, to_s=9.0).error_kind is None and ctx.frames_left == 0
    out = find(ctx, 4.0, 20.0)
    assert out.error_kind == "usage" and "needs 32 frames but only 0 are left" in out.text


@pytest.mark.parametrize("style", E.STYLES)
def test_what_the_vision_model_is_sent(tmp_path, video, style):  # noqa: F811
    ctx = context(tmp_path, video, frame_style=style)
    find(ctx, 4.0, 20.0)
    sent = ctx.vision_client.sent[0]
    assert sent["user"].endswith("Action: the man crouches in the corner") and "32 frames cover 16.0 s" in sent["user"]
    text = sent["system"] + sent["user"]
    assert "V1" not in text and "4.0 s" not in text and "20.0" not in text  # not even where the range is
    if style == "labelled":
        assert [x[0] for x in sent["media"]] == [f"Frame {i}" for i in range(1, 33)]


def test_the_strip_is_below_the_untouched_picture():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (H, W, 3), np.uint8)
    out = [B.add_strip(img, i, 28) for i in range(1, 33)]
    assert all((o[:H] == img).all() and o.shape == (H + 28, W, 3) for o in out)
    strips = [o[H:] for o in out]
    assert all((x < 100).sum() > 100 for x in strips)  # something dark is written on each
    assert len({x.tobytes() for x in strips}) == 32  # and each number looks different
    ys, xs = np.where(strips[31].min(axis=2) < 100)
    assert ys.min() > 0 and ys.max() < 27 and xs.min() > 0 and xs.max() < W - 1  # not cut off


def test_gemini_gets_each_label_before_its_picture():
    s = S.model_copy(update={"gemini_api_key": SecretStr("k")})
    client, got = GeminiClient(s.captioning, s), {}

    async def generate(**kw):
        got.update(kw)
        return SimpleNamespace(text="{}", usage_metadata=None, candidates=[], prompt_feedback=None)

    client.client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    asyncio.run(client.ask_images([("Frame 1", b"a"), ("Frame 2", b"b")], "sys", "user", {"type": "object"}, max_tokens=7))
    parts = got["contents"][0].parts
    assert [p.text or p.inline_data.data for p in parts] == ["Frame 1", b"a", "Frame 2", b"b", "user"]
    assert got["config"].max_output_tokens == 7


# ---------------------------------------------------------------- the action text


def test_an_action_must_not_name_a_time():
    assert parse_action('{"action": "two men in  white run"}') == "two men in white run"
    for bad in ("a man runs at 12 s", "a man runs at 12.5s", "a man runs at 1:20", "he waits 5 seconds"):
        with pytest.raises(ValueError, match="names a time"):
            parse_action(json.dumps({"action": bad}))


def test_the_action_is_asked_once_and_without_times_or_type(tmp_path):
    s = S.model_copy(update={"paths": S.paths.model_copy(update={"zoom_cache": tmp_path})})
    v = Vision('{"action": "a man walks back in"}')
    for cached in (False, True):
        a = asyncio.run(action_text(s, v, "gemini", "what happens after he jumps", "E2 shows it", ["a man walks in"]))
        assert (a.text, a.cached) == ("a man walks back in", cached)
    assert len(v.sent) == 1 and a.cost_usd == 0
    assert "- a man walks in" in v.sent[0]["user"] and "next" not in v.sent[0]["user"]


# ---------------------------------------------------------------- look rules


def result(a, z, seen=None, duration=100.0):
    f, t = seen or (None, None)
    return B.BoundariesResult(handle="B1", video_id="V", start_s=a, end_s=z, n_frames=32, action="x",
                              visible="yes" if seen else "no", first_frame=1, last_frame=1, seen_from_s=f, seen_to_s=t,
                              starts_before=bool(seen) and f <= a and a > 0, ends_after=bool(seen) and t >= z and z < duration,
                              evidence="", notes=[], budget="", clip_path=None, usage={})


def go(start, end, truth, duration=100.0, fail=()):
    """A perfect vision model for an action at `truth`; `fail`: numbers of the looks that give no valid reply."""
    asked = []

    async def look(a, z):
        asked.append((a, z))
        if len(asked) in fail:
            return None
        f, t = (max(a, truth[0]), min(z, truth[1])) if truth else (0, 0)
        return result(a, z, (f, t) if f < t else None, duration)

    return asyncio.run(refine(look, start, end, duration, CFG)), asked


def test_one_look_with_padding():
    r, asked = go(20, 30, (22, 27))
    assert asked == [(12, 38)] and (r.start, r.end) == (22, 27)
    assert ranges(2, 95, 100, CFG) == [(0, 32), (68, 100)]  # clamped to the video


def test_a_long_range_is_looked_at_from_both_ends():
    r, asked = go(20, 60, (18, 63))
    assert asked == [(12, 44), (36, 68)] and (r.start, r.end) == (18, 63)
    assert [x["role"] for x in r.looks] == ["start", "end"]
    r, _ = go(20, 60, (18, 63), fail=(1,))  # one look gives nothing: only the other edge changes
    assert (r.start, r.end) == (20, 63)


def test_a_cut_off_action_gets_another_look_on_that_side():
    r, asked = go(40, 50, (25, 47))
    assert asked == [(32, 58), (8, 40)] and (r.start, r.end) == (25, 47)
    r, asked = go(40, 50, (25, 70))
    assert asked[1:] == [(8, 40), (50, 82)] and (r.start, r.end) == (25, 70)
    r, asked = go(20, 60, (5, 90))  # two looks used, so only one more: the start comes first
    assert asked == [(12, 44), (36, 68), (0, 20)] and (r.start, r.end) == (5, 68)


def test_something_else_seen_further_out_does_not_move_the_edge():
    async def look(a, z):
        return result(a, z, (32, 47) if a == 32 else (10, 15))

    r = asyncio.run(refine(look, 40, 50, 100.0, CFG))
    assert (r.start, r.end) == (32, 47) and len(r.looks) == 2


def test_the_first_answer_stays_when_nothing_is_seen_or_times_cross():
    assert (go(20, 30, None)[0].start, go(20, 30, None)[0].end) == (20, 30)
    assert (go(20, 30, (22, 27), fail=(1,))[0].start) == 20

    async def crossed(a, z):  # the start is only seen late, the end only early
        return result(a, z, (43, 44) if a == 12 else (36, 37))

    r = asyncio.run(refine(crossed, 20, 60, 100.0, CFG))
    assert (r.start, r.end) == (20, 60)


# ---------------------------------------------------------------- the test of the tool alone


def test_the_groups():
    assert E.group_of(0.5, True, 0.5) == "correct" and E.group_of(0.1, True, 0.5) == "near"
    assert E.group_of(0, True, 0.5) == "wrong_touching" and E.group_of(0, False, 0.5) == "wrong_far"


def test_the_summary_counts_fixed_and_broken():
    def row(i, group, before, after, visible="yes"):
        look = {"role": "both", "result": {"visible": visible, "starts_before": False, "ends_after": False}, "error": None,
                "tokens_in": 100, "tokens_out": 10, "cost_usd": 0.001, "cached": False, "latency_s": 1.0}
        return {"id": str(i), "group": group, "video": f"v{i % 3}", "spans": [[0, 1]], "looks": [look], "action_cost_usd": 0.0,
                "iou_before": before, "iou_after": after, "ok_before": before >= 0.5, "ok_after": after >= 0.5}

    rows = [row(0, "near", 0.4, 0.8), row(1, "near", 0.3, 0.6), row(2, "near", 0.2, 0.1), row(3, "correct", 0.6, 0.4),
            {**row(4, "never", 0, 0, "yes"), "spans": []}, {**row(5, "never", 0, 0, "no"), "spans": []}]
    md = E.summary_md(rows, "strip", 200, 1)
    assert "| near | 3 | 3 | 0.30 | 0.50 | 0 | 2 | 2 | 0 |" in md and "| correct | 1 | 1 | 0.60 | 0.40 | 1 | 0 | 0 | 1 |" in md
    assert "| never | 2 | 1 |" in md and "Fixed minus broken: +1** of 4" in md
    assert [r["id"] for r in E.examples(rows)] == ["0", "1", "3"]
