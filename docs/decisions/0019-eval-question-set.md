# 0019: Eval question set: built from UCA, three wordings per event, 50 test events checked by hand

- **Date:** 2026-12-26
- **Status:** Applied. Current files: `eval/questions_dev_v6.json` and `eval/questions_test_v3.json`.
- **Explainer:** `docs/concepts/building-an-eval-set.md`. Build prompt: `docs/prompts/stage6-questions-prompt.md`.

## Context

Stages 7 and 8 compare plain RAG with the agent. Both need the same questions with known answers. UCA gives
sentences with times, and UCF-Crime gives each video's category; everything here is built from those two.

## Decision

1. **Levels.** 0: did anything happen? (from the video's category, no LLM). 1: when did X happen? 2: what
   happened next? (a time) and did A happen before B? (yes/no). 3: an event that never happens (not found).
2. **Every question names its video.** Finding the right video among many is not tested.
3. **Three wordings per event** for levels 1–3: easy (UCA's details), medium (casual), hard (a few hurried
   words, half with a typo). They share one event, so they don't add independent evidence.
4. **Several matching moments:** any of them counts, at most 3; vaguer questions are dropped.
5. **"Next"** is the next non-overlapping UCA event, starting at most 1 s later.
6. **Haiku 5.5 writes, Sonnet 5.5 checks.** Gemini does neither, because it writes our main captions.
7. **Files are never edited.** Each fix is a new version whose header lists what was removed, reworded or
   given a new time.

## The files

| | Dev v6 | Test v3 |
|---|---|---|
| Videos | 32 | 90 |
| When (find) | 98 | 287 |
| Next | 38 | 124 |
| Before (order) | 17 (8 yes, 9 no) | 49 (24 yes, 25 no) |
| Never | 26 | 64 |
| Events | 179 | 524 |
| Level 0 questions | 80 | 216 |
| **All questions** (events × 3 + level 0) | **617** | **1,788** |

Stage 6 cost about $6.35 in API calls. The hand-check and the fixes after it were free.

## The hand-check

Harsh checked 50 events of test v2 against the videos (20 find, 12 next, 8 order, 10 never):
**35 keep, 6 fix, 9 drop.**

| Problem | Events | Source |
|---|---|---|
| Start time too early, by about 2 to 10 s | 5 | UCA |
| Description doesn't match the video | 3 | UCA |
| Bad question | 5 | our generator |
| Dropped without a note | 2 | unknown |

- With the corrected start times, all five time errors still overlap UCA's times by IoU ≥ 0.5 (0.51 to 0.89),
  if UCA's end times are right.
- The other 10 of 50 (**20%, 95% interval about 11–33%**) had a wrong answer or a bad question.
- One mistake repeated: shortening a "never" question removed the detail that made it false ("the man in the
  green coat and the man in gray left" became "two guys leave along road").

## Fixes after the hand-check

- **Test v3:** 28 events removed (9 from the hand-check, 13 loose "never", 5 "next", 1 order), 5 start times
  corrected, 8 events reworded.
- **Dev v6:** 5 events removed (4 "never", 1 "next"), 4 reworded.
- The "never" events were compared with 20 frames per video and UCA's text. The other events were only
  reread against UCA's text.

## Consequences

- Even a perfect system can't reach 100%. The 20% was measured on v2; v3 should be somewhat better, but it
  hasn't been measured again. **Report this error share next to the final scores.**
- The agent and RAG get the same questions, so their difference is still meaningful.
- Short events are fragile: 56 of the 290 test v2 "find" events last under 4 s, where a 2 s error in UCA's
  start can fail a right answer.
- 64 "never" events give a wider margin than the planned 80.

## Known limits

- UCA errors in events nobody watched are still in both files.
- 20 frames per video can miss a short action, so some "never" events may still happen.
- The fixes were made on the files, **not in the generator**. If a new set is built, first change the prompts:
  a "never" question must keep the detail that makes it false, a "next" question must cover all of event A,
  and a state ("parked") must not become an action ("parks").
- Test videos were looked at to repair questions, and `Shoplifting037_x264` and `Normal_Videos_100_x264` were
  used in earlier smoke tests of the tools. No setting was tuned on them. Say so in the Stage 8 write-up.
