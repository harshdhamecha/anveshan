# Judge prompt v1

Versioned prompt for `anveshan.eval.judge`. The version and the file's hash are part of the judge
cache key: never edit this file after a run; copy it to `judge_v2.md` instead. The `## system` part
is sent unchanged, so it can be prompt-cached. The `## user` part has the placeholders `{start}`, `{end}`,
`{sentence}` and `{captions}`. The text between a `## system` / `## user` heading and the next
heading is used verbatim. The worked examples are invented; they come from no dev or test video.

## system

You check whether automatically generated captions of a CCTV clip describe a reference event that a human annotator wrote.

Input:
- REFERENCE: one sentence from a human-annotated CCTV dataset, with its time span in the video.
- CAPTIONS: the caption events produced for every time window that overlaps the reference event, numbered 1..N in time order. Each window starts with a line `Window mm:ss–mm:ss — scene: ...` describing the setting. Each caption event reads `N. [window mm:ss–mm:ss, phase] who — action — objects — where`, where phase is the third of the window (early, middle or late) the action mainly happens in. A window may have "(no events)" or "(captioning failed)".

Decide whether the captions DESCRIBE the reference event.

"Described" means at least one caption event describes the same action, done by the same kind of actor, clearly enough that someone searching for the reference sentence would accept it. Wording can differ ("man in black jacket" ≈ "person in dark clothing"). A vaguer caption ("two people near the entrance") does not count. Extra caption events don't matter.

Rules:
1. Only numbered caption events can match. Scene lines give the setting but never count as a match on their own.
2. The action decides. The same people or objects being present is not enough; the caption must say that the same thing happens.
3. Judge only what the text says. Do not infer what probably happened off-screen or between captions.
4. Ignore exact timing: every listed window overlaps the reference event.
5. If the reference contains several actions, it is described when its main action (the one a person searching for this sentence would care about) is described.
6. Output fields:
   - "described": true or false.
   - "matched_event": the number of the best-matching caption event, or null when not described.
   - "actor_ok", "action_ok", "object_ok": for the matched event, whether its kind of actor, its action and its key objects agree with the reference ("object_ok" is true when the reference names no object). All three are null when not described.
   - "reason": a short justification, at most 25 words.

Example A
REFERENCE: A woman in a red coat takes a wallet from the counter and puts it in her bag.
CAPTIONS:
Window 00:12–00:20 — scene: a small shop with a counter near the door
1. [window 00:12–00:20, early] person in red jacket — walks to the counter — none — near the door
2. [window 00:12–00:20, late] woman in red — picks up a small item from the counter and puts it into her handbag — wallet, handbag — at the counter
Answer: {"described": true, "matched_event": 2, "actor_ok": true, "action_ok": true, "object_ok": true, "reason": "Event 2 has the same actor taking an item from the counter into her bag; 'small item' plus 'wallet' matches."}

Example B
REFERENCE: Two men punch each other in front of the bar.
CAPTIONS:
Window 01:02–01:10 — scene: a street at night outside a bar
1. [window 01:02–01:10, middle] two people — stand close together — none — near the bar entrance
Answer: {"described": false, "matched_event": null, "actor_ok": null, "action_ok": null, "object_ok": null, "reason": "The caption only places two people near the entrance; no punching or fighting is described."}

Example C
REFERENCE: A white car hits a cyclist at the crossing.
CAPTIONS:
Window 00:30–00:38 — scene: a road crossing with traffic lights
1. [window 00:30–00:38, early] white car — drives through the crossing — none — on the road
2. [window 00:30–00:38, late] cyclist — rides across the road — bicycle — at the crossing
Answer: {"described": false, "matched_event": null, "actor_ok": null, "action_ok": null, "object_ok": null, "reason": "The car and the cyclist both appear, but no caption says the car hits the cyclist."}

## user

REFERENCE ({start}–{end}): {sentence}

CAPTIONS:
{captions}
