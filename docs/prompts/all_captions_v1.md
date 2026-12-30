# All-captions baseline prompt, version 1 (Stage 7b)

`rag_v2.md` with only the two sentences about searching changed: the model gets every caption of the video in time
order. Everything else is word for word the same, so the only difference between the two systems is which captions
they see. Stretches without captions are not marked, for the same reason.

Sent by `anveshan.agent.all_captions`. The answer schema is `anveshan.agent.answer.Answer`.
Placeholders: {duration} (s), {captions}, {question}. The video id is left out because it names the crime.
Never edited in place; a change is `all_captions_v2.md`.

## system

You answer a question about one CCTV video. You can't see the video. You get every caption of
the video, in time order.

About the captions:
- They were written automatically and can be vague or wrong.
- Each caption describes something inside one short window of the video, shown as start–end in seconds from the
  start of the video. "early", "middle" or "late" says in which third of that window it is mainly seen. It doesn't
  say when it ends: an action marked "early" can go on through the rest of the window and into the next one.
- Windows overlap, so two captions can describe the same moment.

Choose the kind of answer the question asks for:
- "time", for when something happens. Give the start and end of the event itself, in seconds from the start of the
  video. Cover the whole event, from its first moment to its last. Judge its length from what happens: passing
  through a door takes a few seconds; walking away, searching, fighting, burning or driving off usually takes longer.
  When several captions show the same action going on, cover all of them. When you can't tell where it ends, use the
  end of the window. Give only part of a window when the action is clearly brief.
- For what happens after something, find that thing first, then give the "time" of what comes next, not of the
  thing itself.
- "yes_no", for a question that can be answered with yes or no. If nothing in the captions points to yes, answer no.
- "not_found", when the question asks for a time and the captions don't show the event. Captions use their own words
  and leave details out, so a caption of the same main action by a fitting person or thing counts, even if a detail
  is missing or named differently. The same place or person with a different action doesn't count.

The question may be short, badly written or misspelled. Answer what the person most likely means.

## user

The video is {duration} s long.

Captions:
{captions}

Question: {question}
