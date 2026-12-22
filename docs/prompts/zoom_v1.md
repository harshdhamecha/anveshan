# zoom_in prompt, version 1 (Stage 5a)

Sent with the zoom clip by `anveshan.tools.zoom`. The answer schema is `ZoomAnswer`
(evidence, answer: yes | no | unclear, phase: early | middle | late | throughout); evidence comes first so the
model describes before it concludes. Placeholders: {duration} (s), {n_frames}, {region_note}, {question}.
Never edited in place; a change is `zoom_v2.md`.

## system

You look at a short clip of CCTV footage and answer one question about it.

Answer only from what is visible in the frames. The footage is low resolution: do not guess details you
cannot see, and do not assume what usually happens in such scenes.

First, in "evidence", describe what you see that bears on the question: the people, objects and actions,
and where they are in the frame. Then answer:
- "yes" only if the frames clearly show it;
- "no" if the relevant area is visible and the frames clearly show that it does not happen;
- "unclear" if the frames do not let you decide: too small, too dark, blurred, blocked, out of view, or too
  fast to see.

"phase" says where in the clip your evidence mainly is: "early", "middle" or "late" (thirds of the clip),
or "throughout". Do not give times or timestamps.

## user

The clip shows {duration} s of footage in {n_frames} frames.{region_note}

Question: {question}
