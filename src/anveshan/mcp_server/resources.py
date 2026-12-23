"""Resources, the `investigate` prompt and the clip link (Stage 5b Part D, decision 0018 §6).

Resources are things the *host* (or the user) reads and attaches; tools are things the model calls. So:
- anveshan://videos                          the videos a session can ask about (text)
- anveshan://video/{video_id}/timeline       get_timeline over the whole video, through the session's context, so
                                             its E-handles are the same ones the tools use afterwards
- anveshan://clips/<video>/<start>_<end>.mp4 a clip cut_clip exported (bytes); cut_clip's result links to it

A resource has no `isError`: a bad URI or a failure is a JSON-RPC error. Its message is ours and plain, the same
rule as the tools (no paths, URLs or tracebacks; infra failures get a ref).
"""

from __future__ import annotations

import base64
import re
from pathlib import Path
from urllib.parse import unquote

from mcp import types
from mcp.shared.exceptions import MCPError

from anveshan.config import Settings
from anveshan.mcp_server.errors import failure_text
from anveshan.mcp_server.text import McpText
from anveshan.tools.errors import ToolUsageError
from anveshan.tools.registry import call_tool

VIDEOS_URI = "anveshan://videos"
CLIPS = "anveshan://clips/"
TIMELINE_TEMPLATE = "anveshan://video/{video_id}/timeline"
_TIMELINE = re.compile(r"^anveshan://video/([^/]+)/timeline$")


# ------------------------------------------------------------------ clips


def clip_link(s: Settings, video_id: str, start_s: float, end_s: float, path: str) -> types.ResourceLink | None:
    """The link cut_clip's result carries, or None if the file isn't under paths.evidence_clips."""
    root = s.paths.evidence_clips.resolve()
    p = Path(path).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        return None
    return types.ResourceLink(uri=CLIPS + p.relative_to(root).as_posix(), name=f"{video_id} {start_s:g}–{end_s:g} s",
                              mime_type="video/mp4", size=p.stat().st_size)


def clip_file(s: Settings, uri: str) -> Path:
    """The file behind an anveshan://clips/ URI. Anything that resolves outside paths.evidence_clips (`..`,
    `%2e%2e`, an absolute path, a symlink out) is refused, as is anything that isn't an existing .mp4."""
    root = s.paths.evidence_clips.resolve()
    rel = unquote(uri.removeprefix(CLIPS))
    p = (root / rel).resolve()
    if not rel or not p.is_relative_to(root) or p.suffix != ".mp4" or not p.is_file():
        raise MCPError(types.INVALID_PARAMS, f"no clip at {uri}")
    return p


# ------------------------------------------------------------------ handlers


def videos_text(ctx) -> str:
    """One line per video with events of the session's caption set, in the session's splits, sorted by id.
    Split names are left out: to a host they are just videos."""
    from anveshan.index.build import caption_grid

    rows = ctx.conn.execute(
        "SELECT v.video_id, v.category, v.duration_s FROM videos v WHERE v.split = ANY(%s) AND EXISTS ("
        "SELECT 1 FROM windows w WHERE w.video_id = v.video_id AND w.caption_tag = %s AND w.grid = %s) "
        "ORDER BY v.video_id", (list(ctx.allowed_splits), ctx.caption_tag, caption_grid(ctx.s))).fetchall()
    lines = [f"{vid}  {cat}  {dur:.1f} s" for vid, cat, dur in rows]
    return "\n".join([f"{len(rows)} videos (id, category, length):", *lines])


def resource_handlers(s: Settings, store, text: McpText):
    """The four resource/prompt handlers for `Server(...)`."""

    async def list_resources(rctx, params) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=[types.Resource(
            uri=VIDEOS_URI, name="videos", title="Indexed videos", description=text["resource_videos"],
            mime_type="text/plain")])

    async def list_templates(rctx, params) -> types.ListResourceTemplatesResult:
        return types.ListResourceTemplatesResult(resource_templates=[types.ResourceTemplate(
            uri_template=TIMELINE_TEMPLATE, name="timeline", title="Timeline of one video",
            description=text["resource_timeline"], mime_type="text/plain")])

    async def read(rctx, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
        uri = str(params.uri)
        if uri.startswith(CLIPS):
            p = clip_file(s, uri)
            return types.ReadResourceResult(contents=[types.BlobResourceContents(
                uri=uri, mime_type="video/mp4", blob=base64.b64encode(p.read_bytes()).decode())])
        m = _TIMELINE.match(uri)
        if uri != VIDEOS_URI and m is None:
            raise MCPError(types.INVALID_PARAMS, f"unknown resource {uri}; see resources/list")
        try:
            async with store.session(rctx) as sess:
                if m is None:
                    body = videos_text(sess.ctx)
                else:
                    vid = unquote(m.group(1))
                    v = sess.ctx.video(vid)
                    out = await call_tool(sess.ctx, "get_timeline", {"from_s": 0, "to_s": v.duration_s,
                                                                     "video": vid})
                    if out.error_kind is not None:
                        raise MCPError(types.INVALID_PARAMS, out.text.removeprefix("error: "))
                    body = out.text
        except MCPError:
            raise
        except ToolUsageError as e:  # an unknown video
            raise MCPError(types.INVALID_PARAMS, str(e)) from None
        except Exception as e:  # noqa: BLE001 - database down, a bug: plain line + ref, details in the log
            raise MCPError(types.INTERNAL_ERROR, failure_text("resources/read", e)[0].removeprefix("error: ")) from None
        return types.ReadResourceResult(contents=[types.TextResourceContents(uri=uri, mime_type="text/plain",
                                                                             text=body)])

    prompt = types.Prompt(name="investigate", title="Investigate the footage",
                          description=text["investigate_description"],
                          arguments=[types.PromptArgument(name="question", description=text["investigate_question"],
                                                          required=True),
                                     types.PromptArgument(name="video", description=text["investigate_video"],
                                                          required=False)])

    async def list_prompts(rctx, params) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=[prompt])

    async def get_prompt(rctx, params: types.GetPromptRequestParams) -> types.GetPromptResult:
        if params.name != prompt.name:
            raise MCPError(types.INVALID_PARAMS, f"unknown prompt {params.name!r}; the only prompt is 'investigate'")
        a = params.arguments or {}
        q = (a.get("question") or "").strip()
        if not q:
            raise MCPError(types.INVALID_PARAMS, "the investigate prompt needs a question")
        msg = types.PromptMessage(role="user", content=types.TextContent(text=text.investigate(q, (a.get("video") or "").strip() or None)))
        return types.GetPromptResult(description=prompt.description, messages=[msg])

    return {"on_list_resources": list_resources, "on_list_resource_templates": list_templates,
            "on_read_resource": read, "on_list_prompts": list_prompts, "on_get_prompt": get_prompt}
