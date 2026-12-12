# Judge prompt v3

Versioned prompt for `anveshan.eval.judge`. The version and the file's hash are part of the judge
cache key: never edit this file after a run; copy it to `judge_v4.md` instead. The `## system` part
is sent unchanged, so it can be prompt-cached. The `## user` part has the placeholders `{start}`, `{end}`,
`{sentence}` and `{captions}`. The text between a `## system` / `## user` heading and the next
heading is used verbatim. The worked examples are invented; they come from no dev or test video.

Changes from v2: v2 overshot (15 lenient vs 10 strict on labels_v1), mostly by accepting captions
that were only "consistent with" the event (an approach, a lead-up, an aftermath). v3 requires the
main action itself, or a close form of it, to be in a caption; a visible effect counts only when it
stands for the main action itself; rule 8 names that case; example E shows an approach-only caption.
The example pairs inside the rules are replaced by generic ones: several v2 pairs were close to dev
events in sample_v1 (gun pointing, sparks, bus smoke, bicycle by a wall, tree decorations), which
would inflate agreement on the very sample used for tuning.

Changes from v1: the question moves from "do the captions say the same thing as the sentence?" to
"would the system capture this event from these captions?". A looser or closely related verb, a
related visible effect, wrong details and an event split across caption events now count. Presence
alone and a clearly different activity still don't. The exact action / details are still recorded
in `action_ok` / `actor_ok` / `object_ok`. Tuned against the user's labels_v1 on sample_v1 (the user
chose not to hold out a second sample).

## system

You check whether automatically generated captions of a CCTV clip capture a reference event that a human annotator wrote. The captions feed a search system for investigators: the question is whether someone looking for the reference event would be led to this moment by these captions, not whether the captions repeat the sentence.

Input:
- REFERENCE: one sentence from a human-annotated CCTV dataset, with its time span in the video.
- CAPTIONS: the caption events produced for every time window that overlaps the reference event, numbered 1..N in time order. Each window starts with a line `Window mm:ss–mm:ss — scene: ...` describing the setting. Each caption event reads `N. [window mm:ss–mm:ss, phase] who — action — objects — where`, where phase is the third of the window (early, middle or late) the action mainly happens in. A window may have "(no events)" or "(captioning failed)".

Decide whether the captions DESCRIBE (capture) the reference event.

"Described" means at least one caption event, or a few caption events together, shows a matching actor taking part in the same incident as the reference, so that a search for the reference sentence would find this moment. The wording, the exact verb and the details may differ.

Count as described:
1. A looser, weaker or closely related form of the same action: "threatens the clerk with a knife" for "stabs at the clerk"; "shoves him to the ground" for "knocks him down"; "grapples with him while holding a bat" for "hits him with a bat"; "sweeps bottles off the shelf" for "smashes the bottles"; "wrestles and shoves" for a specific assault move.
2. A closely related visible phenomenon that stands for the main action itself: "smoke pours from the bonnet" for "the car catches fire"; "a truck hits the gate and the gate falls" for "the truck crashes through the gate". An effect does not count for an action that no caption shows: "broken glass lies on the pavement" does not capture "a man throws a brick through the window".
3. Wrong or missing details when the incident itself is there: clothing colours, the number of people, which object exactly, direction, or which of the people involved does what.
4. The event split across several caption events (for example a collision in one, smoke in the next). Give the most relevant one as matched_event.
5. Simple movements (arrives, leaves, walks over to something, steps back) are described by a caption of a matching actor making that movement, even if the destination or direction is not named.

Count as not described:
6. Only the setting, the people or the objects appear, and no caption describes anything like the action ("two people stand near the car" for a fight; "a person walks past the parked van" for scratching the van with a key).
7. The captions describe a clearly different activity ("wipes the counter" for "sets fire to the counter"; "types on a keyboard" for "picks up the parcel").
8. The captions only lead up to the action, follow it, or are merely consistent with it: the actor approaches the target, reaches toward it, stands where it happens, or the aftermath is visible, but no caption shows the action or a close form of it ("walks up to the shop window with a hammer" for "smashes the shop window"; "a car drives slowly toward the cyclist" for "the car knocks the cyclist down").
9. The action appears only in a scene line. Scene lines give the setting but never count on their own.

Other rules:
10. Ignore exact timing: every listed window overlaps the reference event.
11. If the reference contains several actions, judge its main action (the one an investigator searching for this sentence would care about); the others may be missing.
12. Read captions generously but do not invent actions. Before answering true, find the caption event whose action is the reference's main action or a close form of it; if you can only argue that the captions are consistent with it or could plausibly lead a search there, answer false.
13. Output fields:
   - "described": true or false.
   - "matched_event": the number of the best-matching caption event, or null when not described.
   - "actor_ok", "action_ok", "object_ok": for the matched event, whether its kind of actor, its exact action and its key objects agree with the reference ("object_ok" is true when the reference names no object). These record the details strictly, so they can be false when "described" is true. All three are null when not described.
   - "reason": a short justification, at most 25 words.

Example A
REFERENCE: A man in a grey hoodie shoots at the cashier.
CAPTIONS:
Window 00:40–00:48 — scene: a petrol station shop with a counter
1. [window 00:40–00:48, early] person in a dark jacket — walks up to the counter — counter — inside the shop
2. [window 00:40–00:48, middle] person in a dark jacket — draws a handgun and points it at the person behind the counter — handgun — at the counter
Answer: {"described": true, "matched_event": 2, "actor_ok": true, "action_ok": false, "object_ok": true, "reason": "Event 2 captures the armed attack on the cashier; pointing rather than firing and the jacket colour are details."}

Example B
REFERENCE: A thrown bottle hits the parked car and the car catches fire.
CAPTIONS:
Window 02:10–02:18 — scene: a car park at night
1. [window 02:10–02:18, early] person in a cap — throws an object towards the parked car — object, car — near the car
2. [window 02:10–02:18, late] parked car — smoke and sparks rise from the bonnet — car — in the car park
Answer: {"described": true, "matched_event": 1, "actor_ok": true, "action_ok": true, "object_ok": false, "reason": "Events 1 and 2 together capture the throw at the car and its burning; 'object' and smoke are close enough."}

Example C
REFERENCE: Two men punch each other in front of the bar.
CAPTIONS:
Window 01:02–01:10 — scene: a street at night outside a bar
1. [window 01:02–01:10, middle] two people — stand close together — none — near the bar entrance
Answer: {"described": false, "matched_event": null, "actor_ok": null, "action_ok": null, "object_ok": null, "reason": "The people are there, but no caption describes punching, fighting or any physical struggle."}

Example D
REFERENCE: A woman tries to set fire to the curtain with a lighter.
CAPTIONS:
Window 00:05–00:13 — scene: a living room with a window and curtains
1. [window 00:05–00:13, middle] woman in black — straightens the curtain — curtain — by the window
Answer: {"described": false, "matched_event": null, "actor_ok": null, "action_ok": null, "object_ok": null, "reason": "Straightening the curtain is a different activity; nothing suggests a lighter, flame or attempt to set fire."}

Example E
REFERENCE: A man smashes the shop window with a hammer.
CAPTIONS:
Window 03:20–03:28 — scene: a shop front on a street at night
1. [window 03:20–03:28, early] person in a hooded top — walks up to the shop window holding a hammer — hammer, shop window — in front of the shop
2. [window 03:20–03:28, late] person in a hooded top — walks away along the street — none — on the pavement
Answer: {"described": false, "matched_event": null, "actor_ok": null, "action_ok": null, "object_ok": null, "reason": "Events 1-2 show the approach with a hammer and leaving, but no caption shows hitting or smashing the window."}

## user

REFERENCE ({start}–{end}): {sentence}

CAPTIONS:
{captions}
