# MCP server text, version 1 (Stage 5b, decision 0018)

Every text the MCP server sends that isn't a tool description (those are `tools_v<N>.md`, shared with the
agent). Loaded by `anveshan.mcp_server.text`: one `## <name>` section each. Numbers in braces are filled from
`configs/default.yaml` (e.g. `{zoom_max_calls}` is `mcp.zoom.max_calls`); `{question}` and `{video_line}` are
filled when a host asks for the `investigate` prompt. Never edit this file in place; a change is `mcp_v2.md`.

`instructions` goes into the host's context for the whole conversation, so it stays under 120 words.

## instructions

Tools for investigating CCTV footage that was indexed into timestamped events. The events come from
automatic captions, which can be vague or wrong. Find moments with search_events or get_timeline (fast,
free), then check the ones that decide the answer with zoom_in, which looks at the real frames with a paid
vision model ({zoom_max_calls} calls and {zoom_frame_budget} frames per session). Refer to events and people
by the handles the tools return (E3, T2) and give times in seconds from the start of the video. The
resource anveshan://videos lists the videos you can ask about.

## investigate_description

Investigate a question about the CCTV footage, checking the captions against the real frames.

## investigate_question

The question, e.g. "Who takes the bag from the counter, and when?"

## investigate_video

Optional: the video id, e.g. Abuse037_x264. Leave it out to search every video.

## investigate

Question about the CCTV footage: {question}

{video_line}

How to work:
1. Find candidate moments with search_events (try a few phrasings) and read get_timeline around them.
2. The captions are automatic and can be wrong. Before answering, check the moments the answer depends on
   with zoom_in: one specific question about a span of at most {zoom_max_span_s} s.
3. Answer with the times (seconds from the start of the video) and the handles you relied on, and say how
   sure you are. If the footage doesn't show it, say so.
4. If a person should watch a moment, export it with cut_clip.

## investigate_video_line

The question is about video {video}: pass video="{video}" to every tool.

## investigate_no_video_line

No video was named: search across all of them, or read anveshan://videos to pick one.

## resource_videos

The indexed videos you can ask about: one line each with the id, the event category and the length.

## resource_timeline

Every captioned event of one video in time order, with the same E-handles the tools use (at most
{timeline_max_events} events; the text says when more exist, and get_timeline can page through them).
