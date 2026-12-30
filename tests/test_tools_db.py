"""Stage 5a tools on a small synthetic index in the test database (skipped when Postgres isn't running)."""

import asyncio

import pytest

from anveshan.index import db
from anveshan.index import search as S
from anveshan.index.build import (
    CaptionSet,
    caption_grid,
    compute_groups,
    embedded_text,
    event_key,
    write,
)
from anveshan.tools.context import ToolContext
from anveshan.tools.registry import call_tool
from tests.test_index_db import EMB, S_

TAG = S_.captioning.gemini.tag  # the caption set the `gemini` vision role reads
PHASE = {0: "late", 1: "early", 2: "middle"}

# (video, window_idx, kept, status, [(who, action, where), ...]); vidA is 60 s, so its grid has 10 windows
WINDOWS = [
    ("vidA", 0, True, "ok", [("a man in a red shirt", "opens the shop door", "at the entrance"),
                             ("a woman", "pays at the counter", "by the till")]),
    ("vidA", 1, True, "ok", [("a man in a red shirt", "opens the shop door", "at the entrance")]),
    ("vidA", 2, False, "ok", [("a dog", "sleeps", "under a bench")]),
    ("vidA", 3, False, "ok", []),
    ("vidA", 4, True, "ok", []),
    ("vidA", 5, True, "failed", []),
    ("vidA", 6, True, "ok", [("a person", "runs across the road", "on the street"),
                             ("a cyclist", "rides past", "in the bike lane"),
                             ("a bus", "stops", "at the kerb")]),
    # windows 7-9 have no row at all (test-split style: gated out before captioning)
    ("vidB", 0, True, "ok", [("a man in a red shirt", "opens the shop door", "at the entrance")]),
]


def caption_set(video_a: str = "vidA") -> CaptionSet:
    grid = caption_grid(S_)
    videos = [{"video_id": v, "split": "dev", "category": "Test", "duration_s": 60.0} for v in (video_a, "vidB")]
    wins, evs = [], []
    for vid, w, kept, status, events in WINDOWS:
        vid = video_a if vid == "vidA" else vid
        st, en = 6.0 * w, 6.0 * w + 8
        wins.append({"caption_tag": TAG, "grid": grid, "video_id": vid, "window_idx": w, "start_s": st, "end_s": en,
                     "status": status, "scene": "a shop", "gate_kept": kept, "gate_name": "test"})
        for i, (who, action, where) in enumerate(events):
            evs.append({"event_key": event_key(TAG, grid, vid, w, i), "caption_tag": TAG, "grid": grid,
                        "video_id": vid, "window_idx": w, "event_idx": i, "start_s": st, "end_s": en,
                        "phase": PHASE[i], "who": who, "action": action, "objects": ["door"] if i == 0 else [],
                        "place": where, "anomaly": action == "runs across the road", "is_duplicate": False,
                        "gate_kept": kept, "text": embedded_text(S_.index.text_template, who, action, where)})
    return CaptionSet(TAG, grid, "dev", videos, [], wins, evs, "test")


def fill(cs: CaptionSet):
    """The test database, holding only this caption set."""
    try:
        c = db.connect(S_, test=True)
    except db.DatabaseUnavailable as e:
        pytest.skip(f"Postgres not running ({e}); start it with `docker compose up -d`")
    c.execute("TRUNCATE videos, embedding_models, embedding_cache, event_groups, event_embeddings CASCADE")
    vecs = {"fake-a": EMB["fake-a"].embed_documents([e["text"] for e in cs.events])}
    write(c, S_, cs, vecs, {"fake-a": compute_groups(cs, "fake-a", vecs["fake-a"], 0.9)})
    return c


@pytest.fixture
def conn():
    c = fill(caption_set())
    yield c
    c.close()


def ctx_for(conn, video="vidA", surface="agent", s=S_):
    return ToolContext(s, conn, "dev", "gemini", video, embedder=EMB["fake-a"], surface=surface)


def run(ctx, name, args):
    return asyncio.run(call_tool(ctx, name, args))


def test_search_events_equals_index_search(conn):
    ctx = ctx_for(conn)
    for q, f in [("a man opens the door", {}), ("someone running", {"after": 30.0}),
                 ("a person pays", {"before": 10.0, "k": 1})]:
        out = run(ctx, "search_events", {"query": q, **f})
        k = f.get("k", S_.tools.search.k)
        t_range = None if not ({"after", "before"} & set(f)) else (f.get("after", -1e9), f.get("before", 1e9))
        ref = S.search(conn, S_, EMB["fake-a"].query_vector(q), caption_tag=TAG, video_id="vidA", t_range=t_range,
                       window_set="gated", k=k, collapse=True)
        assert [h.event_key for h in out.result.hits] == [h.event_key for h in ref]
        assert [h.n_repeats for h in out.result.hits] == [h.n_collapsed for h in ref]
    # gated: the dog in gated-out window 2 is never returned
    assert all("dog" not in h.text for h in run(ctx, "search_events", {"query": "a dog sleeps", "k": 10}).result.hits)


def test_search_scope_and_handles(conn):
    ctx = ctx_for(conn)
    out = run(ctx, "search_events", {"query": "door", "video": "vidB"})
    assert out.error_kind == "usage" and "out of scope" in out.text
    a = run(ctx, "search_events", {"query": "a man opens the shop door"}).result.hits[0]
    b = run(ctx, "get_timeline", {"from_s": 0, "to_s": 8}).result.events
    assert a.handle in {e.handle for e in b if e.event_key == a.event_key}  # same event, same handle
    mcp = ctx_for(conn, video=None, surface="mcp")
    hits = run(mcp, "search_events", {"query": "a man opens the shop door"}).result.hits
    assert {h.video_id for h in hits} == {"vidA", "vidB"}  # unscoped (MCP): every video
    assert "say which video" in run(ctx_for(conn, video=None), "search_events", {"query": "x"}).text


def test_several_splits(conn):
    """An MCP context (decision 0018) serves videos of every listed split; the eval's context only its own."""
    conn.execute("UPDATE videos SET split = 'test' WHERE video_id = 'vidB'")
    one = ctx_for(conn, video=None, surface="mcp")
    out = run(one, "get_timeline", {"video": "vidB", "from_s": 0, "to_s": 8})
    assert out.error_kind == "usage" and "no video 'vidB' in the dev index" in out.text
    both = ToolContext(S_, conn, "dev", "gemini", None, embedder=EMB["fake-a"], surface="mcp", splits=("dev", "test"))
    assert run(both, "get_timeline", {"video": "vidB", "from_s": 0, "to_s": 8}).error_kind is None
    assert run(both, "get_timeline", {"video": "vidA", "from_s": 0, "to_s": 8}).error_kind is None
    out = run(both, "get_timeline", {"video": "nope", "from_s": 0, "to_s": 8})
    assert out.error_kind == "usage" and "no video 'nope' in the indexed videos" in out.text


def test_timeline_order_collapse_and_coverage(conn):
    out = run(ctx_for(conn), "get_timeline", {"from_s": 0, "to_s": 70})
    r = out.result
    # inside a window, events are ordered by phase (early < middle < late), not by event index
    keys = [(e.window_idx, e.text.split()[1]) for e in r.events]
    assert keys[0] == (0, "woman") and keys[1] == (0, "man")  # early (idx 1) before late (idx 0)
    assert [k for k in keys if k[0] == 6] == [(6, "cyclist"), (6, "bus"), (6, "person")]  # early, middle, late
    man = next(e for e in r.events if e.text.startswith("a man"))
    assert man.window_idx == 0 and man.n_repeats == 1  # window 1's repeat collapsed into window 0's copy
    gaps = [(g.start_s, g.end_s, g.kind) for g in r.gaps]
    assert gaps == [(14.0, 24.0, "gate"), (24.0, 32.0, "nothing"), (32.0, 36.0, "failed"), (44.0, 60.0, "gate")]
    assert "note: to_s=70.0 is past the end" in out.text
    assert "14.0–24.0 s  [not captioned: no activity detected]" in out.text
    assert "32.0–36.0 s  [not captioned: captioning failed]" in out.text


def test_timeline_truncation(conn):
    s = S_.model_copy(update={"tools": S_.tools.model_copy(update={
        "timeline": S_.tools.timeline.model_copy(update={"max_events": 2})})})
    out = run(ctx_for(conn, s=s), "get_timeline", {"from_s": 0, "to_s": 60})
    assert out.result.n_events_total == 5 and len(out.result.events) == 2
    assert "3 more events after 0.0 s are left out" in out.text
    assert all(g.start_s < 36.0 for g in out.result.gaps)  # no gaps after the first left-out event


def test_timeline_usage_errors(conn):
    ctx = ctx_for(conn)
    assert "later than" in run(ctx, "get_timeline", {"from_s": 10, "to_s": 5}).text
    assert "past the end" in run(ctx, "get_timeline", {"from_s": 61, "to_s": 65}).text
