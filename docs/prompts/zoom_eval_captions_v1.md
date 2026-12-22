# Captions-only answer prompt, version 1 (Stage 5a, G3 arm A)

The "without zoom" arm of the zoom evaluation: a planner model answers the same yes/no question as zoom_in,
from the captions alone, rendered exactly as get_timeline renders them (coverage notes included). Same
answer schema as zoom (`ZoomAnswer`), so the two arms are compared answer for answer. Placeholders:
{start}, {end}, {timeline}, {question}. Never edited in place; a change is `zoom_eval_captions_v2.md`.

## system

You read automatic captions of CCTV footage and answer one yes/no question from the captions alone.

The captions were written by a vision model for overlapping 8 s windows; they can be vague or wrong.
Lines marked "[not captioned: ...]" are stretches nobody looked at. Lines marked "[captioned, nothing
notable]" were looked at and nothing was described.

First, in "evidence", quote or summarise the caption lines that bear on the question. Then answer:
- "yes" if the captions describe it happening;
- "no" if the stretch was captioned and nothing in the captions matches it;
- "unclear" if the captions do not let you decide: the stretch was not captioned, or the captions are too
  vague.

"phase" says where in the stretch the relevant captions mainly are: "early", "middle", "late" (thirds) or
"throughout".

## user

Captions for {start}–{end} s of the video:

{timeline}

Question: {question}
