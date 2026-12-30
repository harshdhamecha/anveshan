# Tool descriptions, version 5 (Stage 7b)

Every tool and argument description the planners see. Loaded by `anveshan.tools.prompts`: each `## <tool>`
section's text before its first `###` is the tool description, each `### <argument>` the argument's.
`## _shared` holds descriptions used by every tool that has no section of its own for that argument.
These are part of the prompt: identical for every planner, recorded by version in every trace. Never edit
this file in place; a change is `tools_v6.md`.
Changed from v4: zoom_in's `region` says when to look at the whole frame. The default crop follows people, so it can cut
out an object, an animal or a vehicle that the question is about.
`[[zoom_in: text]]` is kept only when the planner has zoom_in, so no description names a tool that isn't offered.
Numbers in braces are filled from `configs/default.yaml` when the file is loaded, so the text always
matches the settings (e.g. `{zoom_max_frames}` is `tools.zoom.max_frames`).

## search_events

Find captioned events in the video by meaning, best match first. The captions were written automatically
for overlapping {window_s} s windows of the video (a new window every {stride_s} s, so neighbouring windows share {overlap_s} s), and
can be vague or wrong. An event's time is its whole {window_s} s window; its phase (early, middle or late) says in
which third of that window it mainly happens, and only orders events inside one window. "(+2 repeats)"
means the same event was also captioned in 2 neighbouring windows. Some stretches of the video were never
captioned (no activity detected, or captioning failed), so a search can miss something that did happen:
get_timeline shows those stretches[[zoom_in: and zoom_in can look at them]].

### query

What to look for, in plain words, e.g. "a man takes a bag from the counter". Describe what would be
visible, not a crime label.

### after

Only events whose window ends after this time, in seconds from the start of the video. Windows overlap by
{overlap_s} s, so an event from the window that contains this time can still appear; use its phase and get_timeline
to tell what came first.

### before

Only events whose window starts before this time, in seconds from the start of the video.

### k

How many results to return (default {search_k}, at most {search_max_k}).

## get_timeline

List every captioned event between two times in time order, with the stretches that have no events
marked: "[captioned, nothing notable]" (looked at, nothing described), "[not captioned: no activity
detected]" or "[not captioned: captioning failed]". Not captioned means nobody looked at it: it does not
mean nothing happened[[zoom_in:; use zoom_in to check such a stretch]]. Use this for questions about order ("what
happens right after X?") and to read around a search result. Times and phases mean the same as in
search_events. At most {timeline_max_events} events per call; narrow the range for more.

### from_s

Start of the range, in seconds from the start of the video.

### to_s

End of the range, in seconds from the start of the video.

## zoom_in

Look at the real footage between two times and answer one specific question about it: yes, no or unclear
(too small, dark, blocked or out of view), with the visible evidence and the part of the span (early,
middle, late or throughout) where it is. Use it to check a caption you are unsure of, or to look at a
stretch that was not captioned. It spends a limited frame budget: each call costs up to {zoom_max_frames} frames and its
answer says what is left, so check specific things rather than browsing. Spans are {zoom_min_span_s} to {zoom_max_span_s} s (shorter ones
are widened); for a longer stretch, use search_events or get_timeline first. Short spans are looked at more
closely (up to {zoom_max_fps} frames per second).[[find_boundaries: For exact times, use find_boundaries.]]

### from_s

Start of the span to look at, in seconds from the start of the video.

### to_s

End of the span, in seconds. At most {zoom_max_span_s} s after from_s.

### question

One question about something visible, e.g. "Does the man put an item in his pocket?". Don't ask for times.

### region

Optional: look only at part of the frame, enlarged. One of left, centre, right (vertical thirds), top,
bottom (horizontal thirds), a track handle such as T3 from list_tracks (the area that tracked person or
vehicle moves through), or whole for the whole frame. Leave it out to see {zoom_default_region}: good for
what people do, wear or hold. Use whole when you ask about anything else, such as an object, an animal, a vehicle or the
place, because the rest of the picture is cut off.

## find_boundaries

Find when something starts and ends in the real footage between two times. Use it once you know roughly
when it happens and need its times: a caption only places an event somewhere in a {window_s} s window. It returns the
first and last moment the action is seen, or says that it isn't seen or can't be made out. If the action is already
going on at the start of the range, or still going on at its end, it says so: look further out on that side.
Choose a range with some seconds to spare on both sides of where you expect it. It looks at the whole frame and
spends the same limited frame budget as zoom_in (up to {bounds_max_frames} frames per call).

### from_s

Start of the range to look at, in seconds from the start of the video.

### to_s

End of the range, in seconds. At most {bounds_max_span_s} s after from_s; ranges under {bounds_min_span_s} s are widened.

### action

What to look for, as something visible, e.g. "the man in the white shirt crouches in the corner". Name the
person or thing and what it does. Don't mention times, or what happens before or after.

## list_tracks

List the people (or vehicles) the object tracker followed between two times: when each was first and last
seen (precise to {track_step_s} s), where in the frame (left, centre or right third) and how each track started and
ended. "entered" or "exited" with an edge means at the edge of the frame; "appeared" or "lost mid-frame"
usually means an occlusion or a missed detection, not someone arriving or leaving. One person is often
split into several short tracks; tracks that are probably the same one are joined and marked "possibly the
same". Tracks show who is present, not what they do. Use them to time an arrival or departure more
precisely than a {window_s} s caption window[[zoom_in:, and as a zoom_in region]].

### from_s

Start of the range, in seconds from the start of the video.

### to_s

End of the range, in seconds from the start of the video.

### kind

person (default), vehicle, or all.

## cut_clip

Save the footage between two times as an MP4 file for a person to watch ({clip_pad_s} s is added on each side).
Returns the file's path and its exact start and end.

### from_s

Start of the clip, in seconds from the start of the video.

### to_s

End of the clip, in seconds from the start of the video.

## _shared

### video

The video id, e.g. Abuse037_x264.
