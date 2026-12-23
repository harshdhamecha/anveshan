"""Stage 5b: the MCP server, in-process through the SDK's own `Client` (decision 0018).

DB tests use the synthetic index of tests/test_tools_db.py in the test database and skip when Postgres is down.
No live models: a bag-of-words embedder, no reranker unless a test brings a failing one.

`Client(server, mode="legacy")` speaks the handshake-era protocol (one connection per client, like Claude Code
today); `mode="auto"` probes `server/discover` and, since the SDK serves it, picks the stateless 2026-07-28
revision, where every request gets a new connection.
"""

import asyncio
import base64
import json
import re
from types import SimpleNamespace

import pytest
from mcp import Client, types
from mcp.shared.exceptions import MCPError

from anveshan.index import db
from anveshan.index.build import compute_groups, write
from anveshan.index.rerank import RerankerUnavailable
from anveshan.mcp_server import server as srv_mod
from anveshan.mcp_server.server import build_server
from anveshan.tools.context import ToolContext
from anveshan.tools.registry import tool_schemas
from tests.test_index_db import EMB, S_
from tests.test_tools_db import caption_set

M = S_.mcp


@pytest.fixture
def conn():
    try:
        c = db.connect(S_, test=True)
    except db.DatabaseUnavailable as e:
        pytest.skip(f"Postgres not running ({e}); start it with `docker compose up -d`")
    c.execute("TRUNCATE videos, embedding_models, embedding_cache, event_groups, event_embeddings CASCADE")
    cs = caption_set()
    vecs = {"fake-a": EMB["fake-a"].embed_documents([e["text"] for e in cs.events])}
    write(c, S_, cs, vecs, {"fake-a": compute_groups(cs, "fake-a", vecs["fake-a"], 0.9)})
    yield c
    c.close()


def opener(conn, reranker=None, opened=None):
    """Session contexts on the shared test connection (the real opener gives each its own)."""
    def open_ctx():
        ctx = ToolContext(S_, conn, M.splits[0], M.vision, None, embedder=EMB["fake-a"], reranker=reranker,
                          surface="mcp", splits=("dev",), frame_budget=M.zoom.frame_budget, max_calls=M.zoom.max_calls)
        ctx.conn = _NoClose(conn)
        if opened is not None:
            opened.append(ctx)
        return ctx
    return open_ctx


class _NoClose:
    """The fixture owns the connection; a session closing must not close it."""

    def __init__(self, c):
        self._c = c

    def close(self):
        pass

    def __getattr__(self, name):
        return getattr(self._c, name)


def serve(server, *clients):
    """Run `async def f(c)` for each client against `server`, each on its own legacy connection."""
    async def main():
        out = []
        for mode, f in clients:
            async with Client(server, mode=mode) as c:
                out.append(await f(c))
        return out
    return asyncio.run(main())


def text(r) -> str:
    return r.content[0].text


SEARCH = {"query": "a man opens the shop door", "video": "vidA"}


# ------------------------------------------------------------------ tools/list (no database needed)

def test_tools_list_is_our_schemas_byte_for_byte():
    server = build_server(S_, open_ctx=lambda: pytest.fail("tools/list must not open a session"))

    async def f(c):
        return (await c.list_tools()).tools
    (tools,) = serve(server, ("legacy", f))
    ours = {t["function"]["name"]: t["function"] for t in tool_schemas(S_, surface="mcp", scoped=False)}
    assert [t.name for t in tools] == list(ours) == ["search_events", "get_timeline", "zoom_in", "list_tracks",
                                                     "cut_clip"]
    for t in tools:
        assert t.description == ours[t.name]["description"]
        assert json.dumps(t.input_schema, sort_keys=True) == json.dumps(ours[t.name]["parameters"], sort_keys=True)
        assert "video" in t.input_schema["properties"]
        assert t.output_schema is None
    ann = {t.name: t.annotations for t in tools}
    assert all(ann[n].read_only_hint for n in ("search_events", "get_timeline", "list_tracks", "zoom_in"))
    assert ann["zoom_in"].open_world_hint and not ann["search_events"].open_world_hint
    assert ann["cut_clip"].read_only_hint is False and ann["cut_clip"].destructive_hint is False


def test_sdk_still_exposes_the_connection():
    """sessions._connection reads ServerSession._connection (private in mcp 2.3.0); fail loudly if it moves."""
    from mcp.server.session import ServerSession

    assert "_connection" in ServerSession.__init__.__code__.co_names


# ------------------------------------------------------------------ tools/call

def test_success_has_text_and_structured_content(conn):
    server = build_server(S_, open_ctx=opener(conn))

    async def f(c):
        return await c.call_tool("search_events", SEARCH)
    (r,) = serve(server, ("legacy", f))
    assert r.is_error is False
    assert text(r).startswith('search "a man opens the shop door" in vidA:')
    assert r.structured_content["hits"][0]["handle"] == "E1"
    assert r.structured_content["hits"][0]["video_id"] == "vidA"


def test_handles_last_a_session_and_sessions_are_independent(conn):
    server = build_server(S_, mode="connection", open_ctx=opener(conn))

    async def first(c):
        a = await c.call_tool("get_timeline", {"video": "vidB", "from_s": 0, "to_s": 8})  # vidB's event → E1
        b = await c.call_tool("search_events", {"query": SEARCH["query"]})  # cross-video: vidA's and vidB's
        return a, b

    async def second(c):
        return await c.call_tool("search_events", SEARCH)  # a new session numbers from E1 again

    (a, b), c2 = serve(server, ("legacy", first), ("legacy", second))
    assert "E1" in text(a)
    hits1 = {h["event_key"]: h["handle"] for h in b.structured_content["hits"]}
    hits2 = {h["event_key"]: h["handle"] for h in c2.structured_content["hits"]}
    vidb_key = a.structured_content["events"][0]["event_key"]
    assert hits1[vidb_key] == "E1"  # same event, same handle, one call later
    assert hits1 != hits2 and hits2[c2.structured_content["hits"][0]["event_key"]] == "E1"


def test_stateless_clients_get_a_context_per_call_but_stdio_keeps_one(conn):
    opened = []

    async def twice(c):
        await c.call_tool("search_events", SEARCH)
        await c.call_tool("search_events", SEARCH)

    serve(build_server(S_, mode="connection", open_ctx=opener(conn, opened=opened)), ("auto", twice))
    assert len(opened) == 2  # 2026-07-28 over HTTP: no session, a context per call (known limit, 0018)
    opened.clear()
    serve(build_server(S_, mode="process", open_ctx=opener(conn, opened=opened)), ("auto", twice))
    assert len(opened) == 1  # stdio: the process is the session, whatever the revision


def test_zoom_budget_is_per_session(conn):
    server = build_server(S_, open_ctx=opener(conn))

    async def f(c):
        await c.call_tool("search_events", SEARCH)
        ctx = server.sessions._process.ctx
        assert (ctx.frames_left, ctx.calls_left) == (1600, 50)
        ctx.zoom_calls = 50  # as if 50 zooms ran (the zoom itself is tested with a fake model in test_tools_media)
        return await c.call_tool("zoom_in", {"video": "vidA", "from_s": 0, "to_s": 4, "question": "Is a door open?"})
    (r,) = serve(server, ("legacy", f))
    assert r.is_error is True
    assert text(r) == ("error: the zoom budget is used up (50 of 50 calls); start a new session to reset it, "
                       "or answer from what you have")


def test_usage_errors_are_ours_not_the_sdks(conn):
    server = build_server(S_, open_ctx=opener(conn))

    async def f(c):
        return [await c.call_tool("search_events", {"query": "x", "video": "nope"}),
                await c.call_tool("search_events", {"video": "vidA"}),
                await c.call_tool("no_such_tool", {})]
    (rs,) = serve(server, ("legacy", f))
    assert all(r.is_error for r in rs)
    assert text(rs[0]) == "error: no video 'nope' in the indexed videos"
    assert text(rs[1]).startswith("error: ") and "query" in text(rs[1])
    assert "unknown tool 'no_such_tool'" in text(rs[2])


class FailingReranker:
    model_id = "fake-rerank"

    def score(self, query, texts):
        raise RerankerUnavailable("reranker fake: no server at http://localhost:8002/v1 (/home/x/secret.py)")


LEAKS = re.compile(r"http|localhost|:\d{2,5}\b|/home|Traceback|\.py|SELECT", re.IGNORECASE)


def test_infra_failure_is_one_plain_line_with_a_ref_and_the_server_keeps_going(conn, tmp_path):
    server = build_server(S_, open_ctx=opener(conn, reranker=FailingReranker()), trace_dir=tmp_path)

    async def f(c):
        return [await c.call_tool("search_events", SEARCH),
                await c.call_tool("get_timeline", {"video": "vidA", "from_s": 0, "to_s": 8})]
    ((bad, good),) = serve(server, ("legacy", f))
    assert bad.is_error is True and bad.structured_content is None
    m = re.fullmatch(r"error: search_events could not run \(the search ranking service is not responding\)\. "
                     r"Try again shortly; if it keeps failing, report ref ([0-9a-f]{6})\.", text(bad))
    assert m and not LEAKS.search(text(bad))
    assert good.is_error is False  # one failure doesn't take the session down
    recs = [json.loads(x) for x in (tmp_path / "sessions" / "stdio.jsonl").read_text().splitlines()]
    assert [r["tool"] for r in recs] == ["search_events", "get_timeline"]
    assert recs[0]["error_kind"] == "infra" and recs[0]["ref"] == m.group(1) and "8002" in recs[0]["error"]


def test_a_session_that_cannot_open_and_an_unexpected_bug(conn, monkeypatch):
    def no_db():
        raise db.DatabaseUnavailable("cannot reach Postgres at 10.0.0.5:5432 (password=hunter2)")

    async def f(c):
        return await c.call_tool("search_events", SEARCH)
    (r,) = serve(build_server(S_, open_ctx=no_db), ("legacy", f))
    assert r.is_error and "(the video index database is not reachable)" in text(r) and not LEAKS.search(text(r))
    assert "hunter2" not in text(r)

    async def boom(ctx, name, args):
        raise KeyError("internal detail /srv/x.py")
    monkeypatch.setattr(srv_mod, "call_tool", boom)
    (r,) = serve(build_server(S_, open_ctx=opener(conn)), ("legacy", f))
    assert r.is_error and text(r).startswith("error: search_events failed with an internal error. If it keeps")
    assert not LEAKS.search(text(r))


def test_calls_in_one_session_run_one_at_a_time(conn, monkeypatch):
    real, active, peak = srv_mod.call_tool, [0], [0]

    async def slow(ctx, name, args):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        await asyncio.sleep(0.05)
        try:
            return await real(ctx, name, args)
        finally:
            active[0] -= 1
    monkeypatch.setattr(srv_mod, "call_tool", slow)
    server = build_server(S_, open_ctx=opener(conn))

    async def f(c):
        return await asyncio.gather(*(c.call_tool("search_events", {**SEARCH, "query": q})
                                      for q in ("door", "counter", "road", "bench")))
    (rs,) = serve(server, ("legacy", f))
    assert all(not r.is_error for r in rs) and peak[0] == 1
    handles = [h["handle"] for r in rs for h in r.structured_content["hits"]]
    assert len(set(handles)) == len({h["event_key"] for r in rs for h in r.structured_content["hits"]})


# ------------------------------------------------------------------ Part D: clip link, resources, prompt

def _clip_settings(tmp_path):
    return S_.model_copy(update={"paths": S_.paths.model_copy(update={"evidence_clips": tmp_path / "clips"})})


def test_cut_clip_links_its_file_and_the_link_reads_back(tmp_path, monkeypatch):
    """cut_clip itself (ffmpeg on a real video) is covered in test_tools_media; here: what the server adds."""
    from anveshan.tools.clip import ClipResult
    from anveshan.tools.registry import ToolOutput

    s = _clip_settings(tmp_path)
    f = s.paths.evidence_clips / "vidA" / "41.000_51.000.mp4"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"\x00\x00\x00\x18ftypmp42 fake clip")
    (tmp_path / "secret.mp4").write_bytes(b"outside")
    res = ClipResult(video_id="vidA", start_s=41, end_s=51, duration_s=10, path=str(f), notes=[], reused=False)

    async def fake(ctx, name, args):
        return ToolOutput(name, res.render(), res, None)
    monkeypatch.setattr(srv_mod, "call_tool", fake)

    async def go(c):
        r = await c.call_tool("cut_clip", {"from_s": 42, "to_s": 50, "video": "vidA"})
        link = r.content[1]
        blob = (await c.read_resource(link.uri)).contents[0]
        refused = []
        for bad in ("anveshan://clips/../secret.mp4", "anveshan://clips/%2e%2e/secret.mp4",
                    f"anveshan://clips/{tmp_path}/secret.mp4", "anveshan://clips/vidA/nope.mp4", "anveshan://clips/"):
            try:
                await c.read_resource(bad)
            except MCPError as e:
                refused.append(e.error.code)
        return r, link, blob, refused
    stub = SimpleNamespace(trace=[], step=0, conn=None)  # call_tool is faked: no database needed
    (r, link, blob, refused) = serve(build_server(s, open_ctx=lambda: stub), ("legacy", go))[0]
    assert not r.is_error and link.type == "resource_link"
    assert (str(link.uri), link.name, link.mime_type, link.size) == (
        "anveshan://clips/vidA/41.000_51.000.mp4", "vidA 41–51 s", "video/mp4", f.stat().st_size)
    assert base64.b64decode(blob.blob) == f.read_bytes() and blob.mime_type == "video/mp4"
    assert refused == [types.INVALID_PARAMS] * 5


def test_resources_list_videos_and_timeline_share_the_sessions_handles(conn):
    async def go(c):
        res, tpl = await c.list_resources(), await c.list_resource_templates()
        videos = (await c.read_resource("anveshan://videos")).contents[0].text
        timeline = (await c.read_resource("anveshan://video/vidA/timeline")).contents[0].text
        r = await c.call_tool("get_timeline", {"from_s": 0, "to_s": 60, "video": "vidA"})
        try:
            await c.read_resource("anveshan://video/nope/timeline")
        except MCPError as e:
            bad = e.error
        return res, tpl, videos, timeline, r, bad
    (res, tpl, videos, timeline, r, bad) = serve(build_server(S_, open_ctx=opener(conn)), ("legacy", go))[0]
    assert [str(x.uri) for x in res.resources] == ["anveshan://videos"]
    assert [x.uri_template for x in tpl.resource_templates] == ["anveshan://video/{video_id}/timeline"]
    assert videos.splitlines() == ["2 videos (id, category, length):", "vidA  Test  60.0 s", "vidB  Test  60.0 s"]
    assert "dev" not in videos
    assert timeline.startswith("timeline vidA 0.0–60.0 s") and "\nE1 " in timeline
    assert text(r) == timeline  # same session: the tool numbers the events exactly as the resource did
    assert (bad.code, bad.message) == (types.INVALID_PARAMS, "no video 'nope' in the indexed videos")


def test_resource_infra_failure_is_plain(conn):
    def no_db():
        raise db.DatabaseUnavailable("cannot reach Postgres at 10.0.0.5:5432")

    async def go(c):
        try:
            await c.read_resource("anveshan://videos")
        except MCPError as e:
            return e.error
    (err,) = serve(build_server(S_, open_ctx=no_db), ("legacy", go))
    assert err.code == types.INTERNAL_ERROR and "database is not reachable" in err.message
    assert re.search(r"report ref [0-9a-f]{6}\.$", err.message) and not LEAKS.search(err.message)


def test_investigate_prompt_and_instructions():
    async def go(c):
        lst = await c.list_prompts()
        with_video = await c.get_prompt("investigate", {"question": "Who takes {the} bag?", "video": "vidA"})
        without = await c.get_prompt("investigate", {"question": "Who takes the bag?"})
        try:
            await c.get_prompt("investigate", {"question": "  "})
        except MCPError as e:
            empty = e.error.code
        return lst, with_video, without, empty
    (lst, w, wo, empty) = serve(build_server(S_, open_ctx=lambda: None), ("legacy", go))[0]
    (p,) = lst.prompts
    assert p.name == "investigate" and [(a.name, a.required) for a in p.arguments] == [("question", True),
                                                                                       ("video", False)]
    msg = w.messages[0].content.text
    assert w.messages[0].role == "user" and msg.startswith("Question about the CCTV footage: Who takes {the} bag?")
    assert 'pass video="vidA"' in msg and f"{S_.tools.zoom.max_span_s:g} s" in msg
    assert "anveshan://videos" in wo.messages[0].content.text and empty == types.INVALID_PARAMS

    from anveshan.mcp_server.text import load_mcp_text
    ins = load_mcp_text(S_)["instructions"]
    assert len(ins.split()) < 120 and f"{M.zoom.max_calls} calls and {M.zoom.frame_budget} frames" in ins
    assert build_server(S_).instructions == ins


# ------------------------------------------------------------------ Part E: stdio end to end

def test_stdio_end_to_end_starts_without_the_database():
    """A real subprocess on stdio: the handshake and tools/list only work if nothing else wrote to stdout. The
    database isn't touched before the first tool call, so this passes with Postgres down."""
    import sys

    from mcp import StdioServerParameters

    from anveshan.config import ROOT

    async def main():
        params = StdioServerParameters(command=sys.executable, args=["-m", "anveshan.mcp_server"], cwd=str(ROOT))
        async with Client(params, mode="legacy") as c:
            return await c.list_tools(), await c.list_prompts()
    tools, prompts = asyncio.run(main())
    assert [t.name for t in tools.tools] == [t["function"]["name"] for t in tool_schemas(S_, surface="mcp",
                                                                                          scoped=False)]
    assert [p.name for p in prompts.prompts] == ["investigate"]
