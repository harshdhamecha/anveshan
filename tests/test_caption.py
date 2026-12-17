"""Stage 2 captioning: schema, phases, cache, validation/retry, consolidation, clips, viewer.

Model clients are always mocked; no test calls a real API.
"""

import asyncio
import json
from pathlib import Path

import av
import polars as pl
import pytest

from anveshan.caption import runner
from anveshan.caption.cache import cache_key, cache_path, key_inputs, tables_dir
from anveshan.caption.clients import RawResponse
from anveshan.caption.clips import Window, build_model_clips, model_clip_paths
from anveshan.caption.consolidate import build_tables, duplicate_flags, ops_summary
from anveshan.caption.prompt import load_prompt
from anveshan.caption.schema import json_schema, parse_result, phase_interval
from anveshan.config import load_settings

VALID = json.dumps({"scene": "a shop", "events": [
    {"who": "man in red", "action": "takes a bag", "objects": ["bag"], "where": "counter",
     "phase": "middle", "anomaly": True}]})
EMPTY = json.dumps({"scene": "empty street", "events": []})


# ---------------------------------------------------------------- schema and phases


def test_phase_interval_thirds():
    assert phase_interval(6.0, 15.0, "early") == (6.0, 9.0)
    assert phase_interval(6.0, 15.0, "middle") == (9.0, 12.0)
    assert phase_interval(6.0, 15.0, "late") == (12.0, 15.0)


def test_phase_interval_truncated_last_window():
    # last window of a 59.83 s video on the 8/6 grid: [54, 59.83]
    s, e = phase_interval(54.0, 59.83, "late")
    assert e == 59.83 and s == pytest.approx(54 + 2 * 5.83 / 3)
    assert phase_interval(54.0, 59.83, "early")[1] == pytest.approx(54 + 5.83 / 3)


def test_schema_has_no_refs_and_caps_events():
    sch = json_schema(5)
    text = json.dumps(sch)
    assert "$ref" not in text and "$defs" not in text and "confidence" not in text
    assert sch["properties"]["events"]["maxItems"] == 5
    assert set(sch["properties"]["events"]["items"]["properties"]["phase"]["enum"]) == {"early", "middle", "late"}


def test_parse_result_rejects_bad_output():
    assert parse_result(VALID, 5).events[0].phase == "middle"
    with pytest.raises(ValueError):
        parse_result("not json", 5)
    with pytest.raises(ValueError):  # phase outside the enum
        parse_result(VALID.replace('"middle"', '"start"'), 5)
    with pytest.raises(ValueError):  # extra field
        parse_result(VALID.replace('"anomaly": true', '"anomaly": true, "confidence": 0.9'), 5)
    with pytest.raises(ValueError):
        parse_result(json.dumps({"scene": "x", "events": json.loads(VALID)["events"] * 6}), 5)


def test_prompt_v1_loads_and_renders():
    p = load_prompt(1)
    system, user = p.render(5, 8.0)
    assert "At most 5 events" in system and "8 seconds" in user and len(p.sha256) == 64


# ---------------------------------------------------------------- cache key


def _meta(**kw):
    m = {"video_sha256": "abc", "start": 0.0, "end": 8.0, "fps": 2.0, "width": 320, "height": 240,
         "crf": 18, "clip_format_version": 1, "n_frames": 16, "frame_times": [i / 2 for i in range(16)]}
    return {**m, **kw}


def _key(meta=None, model="m", pv=1, psha="p", me=5, req=None):
    return cache_key(key_inputs(meta or _meta(), model, pv, psha, me, req or {"t": 1}))


@pytest.mark.parametrize("change", [
    {"meta": _meta(video_sha256="other")}, {"meta": _meta(start=6.0)}, {"meta": _meta(end=9.0)},
    {"meta": _meta(fps=1.0)}, {"meta": _meta(width=640)}, {"meta": _meta(crf=23)},
    {"model": "m2"}, {"pv": 2}, {"psha": "q"}, {"me": 3}, {"req": {"t": 2}},
])
def test_cache_key_changes_with_every_input(change):
    assert _key(**change) != _key()


def test_cache_key_native_clip_unchanged_by_upscale_support():
    # Stage 2's cached captions must stay hits: no scale fields for native clips
    assert "scale" not in key_inputs(_meta(), "m", 1, "p", 5, {"t": 1})
    assert _key(meta=_meta(scale=1.0)) == _key()


def test_cache_key_upscaled_clip_includes_scale_and_interp():
    up = _meta(width=640, height=480, scale=2.0, interp="cubic")
    assert _key(meta=up) != _key(meta=_meta(width=640, height=480))
    assert _key(meta=up) != _key(meta={**up, "interp": "linear"})


def test_model_setup_qwen_override_gemini_shared():
    from anveshan.caption.__main__ import model_setup

    cfg = load_settings().captioning
    q = cfg.qwen
    assert model_setup(cfg, "qwen") == (q.prompt_version or cfg.prompt_version, float(q.upscale),
                                        q.upscale_interpolation)
    assert model_setup(cfg, "gemini") == (cfg.prompt_version, 1.0, "cubic")


def test_new_qwen_setup_never_writes_over_stage2_captions():
    q = load_settings().captioning.qwen
    if q.upscale != 1 or q.prompt_version is not None:
        assert q.tag != q.stage2_tag


# ---------------------------------------------------------------- runner: retry, failure, cache hit


class FakeClient:
    tag, model_id = "fake", "fake-model"

    def __init__(self, texts):
        self.texts, self.calls = list(texts), 0

    def request_settings(self):
        return {"fake": True}

    async def check(self):
        return {}

    async def caption(self, clip, system, user):
        self.calls += 1
        t = self.texts.pop(0)
        if isinstance(t, Exception):
            raise t
        return RawResponse(text=t, prompt_tokens=100, output_tokens=20, latency_s=0.1)


def _job(tmp_path: Path, idx=0) -> runner.Job:
    clip = tmp_path / f"{idx}.mp4"
    clip.write_bytes(b"x")
    meta = _meta()
    return runner.Job("vid", idx, 0.0, 8.0, clip, meta, "sys", "user",
                      key_inputs(meta, "fake-model", 1, "p", 5, {"fake": True}),
                      cache_path(tmp_path / "captions", "fake", "W8_S6", "dev", "vid", idx))


def _run(client, jobs, force=False):
    return asyncio.run(runner.run_jobs(client, jobs, 4, 5, force=force, progress_every_s=999))


def test_valid_first_try(tmp_path):
    c = FakeClient([VALID])
    (rec, hit), = _run(c, [_job(tmp_path)])
    assert not hit and rec["status"] == "ok" and rec["valid_first_try"] and rec["retries"] == 0
    assert c.calls == 1


def test_invalid_then_valid_retries_exactly_once(tmp_path):
    c = FakeClient(["{oops", VALID])
    (rec, _), = _run(c, [_job(tmp_path)])
    assert c.calls == 2 and rec["status"] == "ok" and not rec["valid_first_try"] and rec["retries"] == 1
    assert rec["prompt_tokens"] == 200  # both attempts are counted (both were billed)


def test_two_invalid_is_recorded_not_raised(tmp_path):
    c = FakeClient(["{oops", "still bad"])
    (rec, _), = _run(c, [_job(tmp_path)])
    assert c.calls == 2 and rec["status"] == "failed" and rec["result"] is None
    assert rec["raw_text"] == "still bad" and "invalid output" in rec["error"]


def test_api_error_is_recorded_not_raised(tmp_path):
    c = FakeClient([RuntimeError("503 overloaded")])
    (rec, _), = _run(c, [_job(tmp_path)])
    assert rec["status"] == "failed" and "503" in rec["error"]


def test_truncated_output_is_invalid(tmp_path):
    class Trunc(FakeClient):
        async def caption(self, clip, system, user):
            self.calls += 1
            return RawResponse(text=VALID[:30], truncated=True, finish_reason="length")

    c = Trunc([])
    (rec, _), = _run(c, [_job(tmp_path)])
    assert c.calls == 2 and rec["status"] == "failed" and "cut off" in rec["error"]


def test_cache_hit_skips_client(tmp_path):
    job = _job(tmp_path)
    _run(FakeClient([VALID]), [job])
    c = FakeClient([])
    (rec, hit), = _run(c, [job])
    assert hit and c.calls == 0 and rec["status"] == "ok"
    # a changed key is a miss, and --force always calls
    job.key_inputs = {**job.key_inputs, "prompt_version": 2}
    c2 = FakeClient([VALID])
    (_, hit2), = _run(c2, [job])
    assert not hit2 and c2.calls == 1
    c3 = FakeClient([VALID])
    _run(c3, [job], force=True)
    assert c3.calls == 1


# ---------------------------------------------------------------- consolidation and duplicates


def test_duplicate_flags():
    acts = ["Takes a bag from the counter.", "takes the bag from counter", "walks away",
            "takes a bag from the counter", "opens the door"]
    assert duplicate_flags(acts) == [False, True, False, True, False]
    assert duplicate_flags([]) == []


def _rec(idx, status, text=None, start=None):
    res = json.loads(text) if text else None
    s = idx * 6.0 if start is None else start
    return {"video_id": "v", "window_idx": idx, "start": s, "end": s + 8, "status": status, "result": res,
            "valid_first_try": status == "ok", "retries": 0 if status == "ok" else 1,
            "error": None if status == "ok" else "invalid", "prompt_tokens": 100, "output_tokens": 30,
            "thinking_tokens": None, "latency_s": 1.0, "frames_sent": 16}


def test_split_folder_holds_tables_and_cache(tmp_path):
    dev, test = (tables_dir(tmp_path, "tag", "W8_S6", sp) for sp in ("dev", "test"))
    assert dev != test and dev.parent == test.parent == tmp_path / "tag" / "W8_S6"
    assert cache_path(tmp_path, "tag", "W8_S6", "dev", "vid", 3) == dev / "vid" / "0003.json"
    assert cache_path(tmp_path, "tag", "W8_S6", "test", "vid", 3).parent.parent == test


def test_partial_run_replaces_only_its_videos_rows():
    from anveshan.caption.consolidate import merge_split_table

    two = json.dumps({"scene": "s", "events": [json.loads(VALID)["events"][0]] * 2})
    old_ev, old_w = build_tables([_rec(0, "ok", VALID) | {"video_id": "a"}, _rec(0, "ok", two) | {"video_id": "b"},
                                  _rec(1, "ok", VALID) | {"video_id": "b"}])
    new_ev, new_w = build_tables([_rec(0, "ok", EMPTY) | {"video_id": "b"}])  # rerun of b, now one empty window
    w = merge_split_table(old_w, new_w, ["b"], ["video_id", "window_idx"])
    ev = merge_split_table(old_ev, new_ev, ["b"], ["video_id", "window_idx", "event_idx"])
    assert w.select("video_id", "window_idx").rows() == [("a", 0), ("b", 0)]  # b's stale window 1 is gone
    assert ev["video_id"].to_list() == ["a"]  # b's old events are gone; a's are untouched
    assert merge_split_table(None, new_w, ["b"], ["video_id", "window_idx"]).equals(new_w)


def test_test_split_tables_never_replace_dev_tables(tmp_path):
    from anveshan.eval.judge_select import load_caption_windows

    s = load_settings()
    s = s.model_copy(update={"paths": s.paths.model_copy(update={"captions": tmp_path})})
    for split, vid in (("dev", "dev_vid"), ("test", "test_vid")):
        rec = _rec(0, "ok", VALID) | {"video_id": vid}
        events, wins = build_tables([rec])
        out = tables_dir(tmp_path, "tag", "W8_S6", split)
        out.mkdir(parents=True)
        events.write_parquet(out / "events.parquet")
        wins.write_parquet(out / "windows.parquet")
    assert list(load_caption_windows(s, "tag", "W8_S6", "dev")) == ["dev_vid"]
    assert list(load_caption_windows(s, "tag", "W8_S6", "test")) == ["test_vid"]


def test_consolidation_tables():
    two = json.dumps({"scene": "s", "events": [json.loads(VALID)["events"][0]] * 2})
    events, wins = build_tables([_rec(0, "ok", VALID), _rec(1, "ok", EMPTY), _rec(2, "failed"),
                                 _rec(3, "ok", two)])
    assert wins.height == 4 and events.height == 3
    st = dict(zip(wins["window_idx"].to_list(), wins["status"].to_list(), strict=True))
    assert st == {0: "ok", 1: "ok", 2: "failed", 3: "ok"}
    w = {r["window_idx"]: r for r in wins.iter_rows(named=True)}
    assert w[1]["n_events"] == 0 and w[2]["n_events"] is None  # empty vs failed are distinguishable
    assert w[3]["n_duplicates"] == 1
    e0 = events.filter(pl.col("window_idx") == 0).row(0, named=True)
    assert (e0["window_start"], e0["window_end"]) == (0.0, 8.0)
    assert e0["event_start"] == pytest.approx(8 / 3) and e0["event_end"] == pytest.approx(16 / 3)
    row = ops_summary(events, wins, model_tag="m", grid="8/6", footage_s=26.0, wall_s=4.0,
                      called_footage_s=26.0, price_in=1.0, price_out=2.0)
    assert row["failed"] == 1 and row["valid_first_try"] == 3 and row["share_zero_events"] == pytest.approx(1 / 3, abs=1e-3)
    assert row["cost_usd"] == pytest.approx((400 * 1 + 120 * 2) / 1e6, abs=1e-4)  # rounded to 4 dp


# ---------------------------------------------------------------- clips on a real video


def _dev_video():
    from anveshan.ingest.runlog import video_dir
    from anveshan.ingest.videos import load_videos

    s = load_settings()
    for e in load_videos(s, "dev"):
        d = video_dir(s, e.video_id, "yolo11m.pt") / "windows_W8_S6.parquet"
        if not d.exists():
            continue
        meta = json.loads((d.parent / "meta.json").read_text())
        if Path(meta["source_path"]).exists():
            return Path(meta["source_path"]), pl.read_parquet(d), meta
    pytest.skip("no Stage 1 outputs with a source video on disk")


def test_model_clip_frames_and_no_audio(tmp_path):
    src, wdf, meta = _dev_video()
    last = wdf.height - 1
    ws = [Window(meta["video_id"], r["window_idx"], r["start"], r["end"], i == last)
          for i, r in enumerate(wdf.iter_rows(named=True)) if i in (0, last)]
    metas = build_model_clips(src, ws, 2.0, 18, tmp_path, "W8_S6")
    for w in ws:
        m = metas[w.window_idx]
        dur = w.end - w.start
        assert abs(m["n_frames"] - dur * 2.0) <= 1
        assert all(w.start - 1e-6 <= t <= w.end + 1e-6 for t in m["frame_times"])
        clip = model_clip_paths(tmp_path, "W8_S6", 2.0, w)[0]
        with av.open(str(clip)) as c:
            assert len(c.streams.audio) == 0
            assert float(c.streams.video[0].average_rate) == 2.0
            assert sum(1 for _ in c.decode(video=0)) == m["n_frames"]


def test_upscaled_model_clips_match_tuning_clips(tmp_path):
    from anveshan.eval.qwen_tuning import build_tuning_clips

    src, wdf, meta = _dev_video()
    ws = [Window(meta["video_id"], r["window_idx"], r["start"], r["end"], False)
          for r in wdf.head(2).iter_rows(named=True)]
    native = build_model_clips(src, ws, 2.0, 18, tmp_path / "p", "W8_S6")
    up = build_model_clips(src, ws, 2.0, 18, tmp_path / "p", "W8_S6", scale=2.0, interp="cubic")
    tune = build_tuning_clips(src, ws, 2.0, 2.0, 2.0, "cubic", 18, tmp_path / "t")
    for w in ws:
        n, u = native[w.window_idx], up[w.window_idx]
        assert "scale" not in n and u["scale"] == 2.0 and u["interp"] == "cubic"
        assert (u["width"], u["height"]) == (2 * n["width"], 2 * n["height"])
        assert model_clip_paths(tmp_path / "p", "W8_S6", 2.0, w, 2.0)[0] != model_clip_paths(
            tmp_path / "p", "W8_S6", 2.0, w)[0]
        # the pipeline sends Qwen exactly the frames the Stage 3c tuning runs were scored on
        tclip = tmp_path / "t" / w.video_id / f"{w.window_idx:04d}.mp4"
        pclip = model_clip_paths(tmp_path / "p", "W8_S6", 2.0, w, 2.0)[0]
        with av.open(str(tclip)) as a, av.open(str(pclip)) as b:
            fa = [f.to_ndarray(format="bgr24") for f in a.decode(video=0)]
            fb = [f.to_ndarray(format="bgr24") for f in b.decode(video=0)]
        assert len(fa) == len(fb) == u["n_frames"] == tune[w.window_idx]["n_frames"]
        assert all((x == y).all() for x, y in zip(fa, fb))


# ---------------------------------------------------------------- viewer


def test_viewer_builds_from_fixture(tmp_path, monkeypatch):
    from anveshan.caption import viewer

    src, wdf, meta = _dev_video()
    vid = meta["video_id"]
    s = load_settings()
    paths = s.paths.model_copy(update={"captions": tmp_path / "captions", "clips": tmp_path / "clips",
                                       "runs": tmp_path / "runs"})
    s = s.model_copy(update={"paths": paths})
    tags = [s.captioning.qwen.tag, s.captioning.gemini.tag]
    for idx in (0, 1):
        r = _rec(idx, "ok", VALID, start=wdf["start"][idx])
        r["video_id"], r["end"], r["attempts"] = vid, wdf["end"][idx], []
        for t in tags:
            p = cache_path(paths.captions, t, "W8_S6", "dev", vid, idx)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(r))
    entry = type("E", (), {"video_id": vid, "category": meta["category"], "path": src})()
    data = viewer.collect(s, "dev", [entry], ["8/6"], tags, tmp_path / "out", force=False)
    assert len(data["videos"]) == 1 and len(data["videos"][0]["grids"]["8/6"]) == 2
    html = viewer.TEMPLATE.replace("/*DATA*/null", json.dumps(data))
    assert "const DATA = {" in html and html.count('"idx":') == 2


# --- Qwen streaming whitespace guard -----------------------------------------------------------

def _chunk(content=None, finish=None, usage=None):
    from types import SimpleNamespace as NS
    choices = [] if content is None and finish is None else [NS(delta=NS(content=content), finish_reason=finish)]
    return NS(choices=choices, usage=usage)


async def _aiter(items):
    for it in items:
        yield it


def _read(chunks, limit=16):
    from anveshan.caption.clients import read_stream
    return asyncio.run(read_stream(_aiter(chunks), limit))


def test_stream_normal_output_uses_server_usage():
    from types import SimpleNamespace as NS
    body = ['{"scene": ', '"a shop",', '\n  ', '"events": []}']
    raw = _read([_chunk(t) for t in body] + [_chunk(finish="stop"),
                _chunk(usage=NS(prompt_tokens=998, completion_tokens=30))])
    assert raw.text == "".join(body) and raw.finish_reason == "stop" and not raw.truncated
    assert (raw.prompt_tokens, raw.output_tokens) == (998, 30)


def test_stream_whitespace_run_aborts_and_is_truncated():
    consumed = []

    def gen():
        yield _chunk('{"scene": "x",')
        for _ in range(1000):  # a loop: the guard must stop reading long before the end
            consumed.append(1)
            yield _chunk("    ")
    raw = _read(gen(), limit=16)
    assert raw.truncated and raw.finish_reason == "whitespace_run"
    assert len(consumed) == 4 and raw.output_tokens == 5 and raw.extra["output_tokens_estimated"]


def test_stream_whitespace_run_counts_across_chunks_and_resets():
    # trailing spaces of one chunk + following whitespace chunks add up; text in between resets
    ok = _read([_chunk('{"a":  '), _chunk("      "), _chunk('"b"'), _chunk("      "), _chunk(finish="stop")], 10)
    assert not ok.truncated
    bad = _read([_chunk('{"a":    '), _chunk("      "), _chunk(finish="stop")], 10)
    assert bad.truncated


def test_stream_whitespace_abort_is_retried_by_runner(tmp_path):
    class LoopThenOk(FakeClient):
        async def caption(self, clip, system, user):
            self.calls += 1
            if self.calls == 1:
                return RawResponse(text="   ", output_tokens=64, finish_reason="whitespace_run", truncated=True)
            return RawResponse(text=VALID, prompt_tokens=100, output_tokens=20)
    c = LoopThenOk([])
    rec, _ = _run(c, [_job(tmp_path)])[0]
    assert c.calls == 2 and rec["status"] == "ok" and rec["retries"] == 1
