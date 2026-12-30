"""Stage 7b Part A: UCF-Crime ids name the crime (Abuse037_x264), so no tool may print one when the context is fixed
to one video. Checked on what `call_tool` really returns, for every tool and its errors."""

import asyncio

import polars as pl
import pytest

from anveshan.tools.context import ToolContext, VideoInfo
from anveshan.tools.registry import call_tool, tools_for
from tests.test_index_db import EMB, S_
from tests.test_tools_db import caption_set, fill
from tests.test_tools_media import DURATION, FakeVision, H, W, video  # noqa: F401 - fixture

ID = "Abuse037_x264"

CALLS = [
    ("search_events", {"query": "a man opens the shop door"}),
    ("search_events", {"query": "door", "after": 29.0}),
    ("search_events", {"query": "door", "after": 500.0}),
    ("search_events", {"query": "door", "k": 0}),
    ("search_events", {"query": "door", "video": "Arson001_x264"}),
    ("search_events", {"query": ""}),
    ("get_timeline", {"from_s": 0, "to_s": 90}),
    ("get_timeline", {"from_s": 90, "to_s": 95}),
    ("get_timeline", {"from_s": 5, "to_s": 1}),
    ("list_tracks", {"from_s": 0, "to_s": 30}),
    ("list_tracks", {"from_s": 0, "to_s": 30, "kind": "vehicle"}),  # none
    ("list_tracks", {"from_s": 90, "to_s": 95}),
    ("zoom_in", {"from_s": 1, "to_s": 3, "question": "Is a door open?"}),
    ("zoom_in", {"from_s": 1, "to_s": 3, "question": "Is a door open?", "region": "T1"}),
    ("zoom_in", {"from_s": 20, "to_s": 23, "question": "Is a door open?", "region": "T1"}),
    ("zoom_in", {"from_s": 1, "to_s": 3, "question": "Is a door open?", "region": "T9"}),
    ("zoom_in", {"from_s": 0, "to_s": 29, "question": "Is a door open?"}),
    ("find_boundaries", {"from_s": 1, "to_s": 9, "action": "a man opens the door"}),
    ("find_boundaries", {"from_s": 50, "to_s": 60, "action": "a man opens the door"}),
    ("no_such_tool", {}),
]


class Vision(FakeVision):
    """Answers zoom_in and find_boundaries, each in its own format."""

    async def ask_video(self, clip, system, user, schema, fps, *, name="caption", **kw):
        r = await super().ask_video(clip, system, user, schema, fps, name=name, **kw)
        if name == "boundaries":
            r.text = '{"evidence": "a man", "visible": "yes", "first_frame": 1, "last_frame": 32}'
        return r


@pytest.fixture
def conn():
    c = fill(caption_set(ID))
    c.execute("INSERT INTO tracks (video_id, track_id, class_name, first_t, last_t, n_frames, mean_conf) "
              "VALUES (%s, 7, 'person', 1, 3, 3, 0.9)", (ID,))
    yield c
    c.close()


def context(conn, path, tmp_path, scoped):
    s = S_.model_copy(update={"paths": S_.paths.model_copy(update={"zoom_cache": tmp_path / "zoom"})})
    ctx = ToolContext(s, conn, "dev", "gemini", ID if scoped else None, embedder=EMB["fake-a"],
                      surface="trial")
    ctx._videos[ID] = VideoInfo(ID, "dev", "Abuse", DURATION)
    ctx._paths, ctx._frame_size[ID], ctx._video_sha[ID] = {ID: path}, (W, H), "f" * 64
    ctx.vision_client = Vision(s.captioning.gemini.tag, "fake-model")
    pl.DataFrame({"t": [1.0, 2.0, 3.0], "track_id": [7] * 3, "class_name": ["person"] * 3, "conf": [0.9] * 3,
                  "x1": [100.0] * 3, "y1": [50.0] * 3, "x2": [130.0] * 3, "y2": [150.0] * 3}
                 ).write_parquet(tmp_path / "detections.parquet")
    ctx.perception_dir = lambda v: tmp_path
    return ctx


def test_no_tool_text_names_the_video_when_it_is_fixed(conn, video, tmp_path):  # noqa: F811
    ctx = context(conn, video, tmp_path, scoped=True)
    assert {n for n, _ in CALLS} >= {t.name for t in tools_for("trial")}  # a new tool needs a line above
    kinds = set()
    for name, args in CALLS:
        out = asyncio.run(call_tool(ctx, name, args))
        kinds.add((name, out.error_kind))
        assert ID not in out.text and ID.split("_")[0] not in out.text, (name, args, out.text)
    for tool in tools_for("trial"):
        assert {(tool.name, None), (tool.name, "usage")} <= kinds  # both a result and an error were checked
    ok = [r["result"] for r in ctx.trace if r["tool"] == "get_timeline" and r["result"]]
    assert ok[0]["video_id"] == ID  # the trace on disk keeps the real id


def test_an_unknown_scope_does_not_print_itself(conn):
    ctx = ToolContext(S_, conn, "test", "gemini", ID, embedder=EMB["fake-a"])  # a dev video in a test context
    out = asyncio.run(call_tool(ctx, "get_timeline", {"from_s": 0, "to_s": 5}))
    assert out.error_kind == "usage" and "Abuse" not in out.text


def test_a_caller_that_picks_the_video_still_sees_the_id(conn, video, tmp_path):  # noqa: F811
    ctx = context(conn, video, tmp_path, scoped=False)
    for name, args in [("search_events", {"query": "door"}), ("get_timeline", {"from_s": 0, "to_s": 20}),
                       ("list_tracks", {"from_s": 0, "to_s": 20}),
                       ("zoom_in", {"from_s": 1, "to_s": 3, "question": "Is a door open?"}),
                       ("find_boundaries", {"from_s": 1, "to_s": 9, "action": "a man opens the door"})]:
        assert ID in asyncio.run(call_tool(ctx, name, {**args, "video": ID})).text


def test_every_look_gets_its_own_handle(conn, video, tmp_path):  # noqa: F811
    ctx = context(conn, video, tmp_path, scoped=True)
    look = {"from_s": 1, "to_s": 3, "question": "Is a door open?"}
    texts = [asyncio.run(call_tool(ctx, "zoom_in", look)).text for _ in range(2)]
    assert [x.splitlines()[0][:4] for x in texts] == ["Z1  ", "Z2  "]
    assert ctx.handles()["looks"] == {"Z1": [ID, 1.0, 3.0], "Z2": [ID, 1.0, 3.0]}
