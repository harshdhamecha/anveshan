# Finding exact times

RAG often finds the right moment and still loses the point, because its start and end are off. This primer explains
why, and designs a tool for it: `find_boundaries`.

- Status: written 2026-12-27, before any code. **Built and tested the same day; not used, because it broke almost as many
  answers as it fixed.** See "What happened". The rest is the plan as we made it.
- The five decisions at the end were settled on 2026-12-27.
- Before this: `how-an-agent-loop-works.md`, and "Temporal IoU" in `rag-baseline-and-scoring.md`.
- Numbers are from the 12 tuning videos and Sonnet's RAG run (`20261227-020807`), unless it says otherwise.

## The words you need

| Word | Meaning |
|---|---|
| Boundary | the start or the end of an event |
| Near-miss | the answer overlaps the event, but IoU is under 0.5 |
| Range | the stretch of video the tool looks at |
| Padding | extra seconds added on each side of the first guess |
| Ceiling | the best score possible if the vision model made no mistakes |

## The problem

Sonnet's RAG gave a time for 163 of the 180 tuning questions that ask for one:

| Result | Answers |
|---|---|
| Correct (IoU ≥ 0.5) | 43 |
| **Near-miss** | **76** |
| Wrong moment | 44 |

Captions can't fix the near-misses. A caption only says "somewhere in this 8 s window, early, middle or late". An
event can start before the window and end two windows later.

### An example

`Shoplifting036_x264`: "When does the guy in the white shirt crouch down in the corner to sort through stuff?"

```
Correct     2.7 – 16.5 s
RAG         0.0 – 32.0 s      IoU 0.43, a near-miss
```

It found the right moment. The answer is just too long.

## The idea

`zoom_in` answers "**is** this happening?". `find_boundaries` answers "**from when to when**?".

A vision model isn't asked for seconds. It gets **numbered frames** and says in which one the action starts and in
which one it ends. We chose the frames, so our code knows the time of each.

```
find_boundaries(from_s=0, to_s=36, action="the man in the white shirt crouches down in the corner")

1. Take 32 frames from the 36 s: one every 1.1 s. Number them 1 to 32.
2. Ask: in which frame do you first see the action, and in which one last?
3. The model says:  first 3, last 15
4. Code turns that into 2.3 – 16.9 s.
```

IoU goes from 0.43 to **0.94**. The model's reply here is invented, to show the best case.

## Four possible replies

| Reply | What it means | What happens |
|---|---|---|
| first and last frame | found it | return the times |
| already going on in frame 1, or still in the last | the event is longer than the range | the tool says so; look further out |
| not visible | the action isn't in these frames | no times |
| unclear | too dark, small or blocked | no times |

"Not visible" matters most. A tool that must always return a time will invent one.

## How precise does it have to be?

Less than you'd think. If **both** edges are too wide by the same amount, this share of our events still passes:

| Each edge off by | Still IoU ≥ 0.5 |
|---|---|
| 1 s | 99% |
| 2 s | 94% |
| 3 s | 81% |

So one frame per second is enough. We don't need a second, closer look for each edge.

## How far should it look?

Too narrow, and the real start or end is outside the range. Too wide, and the frames are far apart and the model has
more to confuse. We take RAG's answer and add padding on both sides:

| Padding | Middle range length | Near-misses with the whole event inside | Ceiling: near-misses fixed |
|---|---|---|---|
| 2 s | 15 s | 30 of 76 | 55 |
| 4 s | 18 s | 42 of 76 | 61 |
| 8 s | 26 s | 55 of 76 | 68 |

The ceiling is higher than the middle column because IoU 0.5 doesn't need the whole event.

With 8 s of padding and a perfect vision model, correct answers would go from 43 to 111 of 180. **The real number will
be much lower.** The table only shows that the range won't be what holds us back.

It can't help much with a wrong moment: even with 8 s of padding, only 15 of those 44 ranges touch the event at all.
Finding another moment is the agent's job.

## How to show the frames

| Way | Good | Bad |
|---|---|---|
| A. A video clip with the number written on each frame | works with Gemini and Qwen; reuses `zoom_in`'s code | the model has to read small numbers |
| B. Separate pictures, each with "Frame 13" as text before it | nothing to read inside the picture | may cost more; less sense of motion |
| C. Ask for seconds directly | simplest | the model must guess times; our clips don't play at normal speed |
| D. Many `zoom_in` calls | no new tool | several paid calls per edge |

Test A against B. In A, the number goes on a strip **under** the picture: our frames are only 320 × 240, so a
label on top could hide something.

## Mistakes to avoid

- **Don't tell the vision model the current guess.** It would tend to agree with it.
- **Describe the action, not the question.** For "what happens after the robber jumps out?", the tool must look for the
  man walking back in, not for the jump.
- **Don't let it turn a time into a refusal.** If it says "not visible", keep the first answer and note the doubt.
  It may simply not see a small action in a dark video.

## Testing it alone

We can test it before there is any agent. Take RAG's saved answers, run the tool on each, and score again:

| Group | Answers | What should happen |
|---|---|---|
| Near-misses | 76 | many become correct |
| Correct | 43 | stay correct |
| Wrong moment | 44 | mostly "not visible" |
| "Never" questions, at a random moment | 27 | "not visible" |

The number that counts is **fixed minus broken**. Fixing 20 and breaking 15 is not a good tool.

The last two groups show whether it makes things up. Without them, a tool that always answers looks fine.

**Cost:** a zoom call costs about $0.002 to $0.003, and this one should be similar. 190 answers and two ways of showing
the frames would then be about $1. We'd run 10 first, read them, and measure the price.

## What happened

**First 10 answers, to choose how to show the frames.** The numbered strip fixed 4 of 5 near-misses, the labelled pictures 1.
The strip was also cheaper ($0.003 a look against $0.008). We took the strip.

**Then all 190.** The good start didn't last:

| Group | Answers | Result |
|---|---|---|
| Near-misses | 76 | 16 became correct (the ceiling was 68) |
| Correct | 43 | 13 became wrong |
| Wrong moment, range far from the event | 29 | it still "saw" the action in 21 |
| "Never" questions | 27 | it saw nothing in all 27, as it should |

**Fixed minus broken: 16 − 13 = +3** of 163. That is +1.8 points, with an interval from −3.7 to +8.9: no clear gain.

A fix and a break, both real:

| | Question | Correct | Before | After |
|---|---|---|---|---|
| Fix | "When does the cop head up to the second floor?" | 22.9–35.1 s | 28.0–38.0 s, IoU 0.47 | 23.3–34.6 s, IoU **0.93** |
| Break | "When does the man in white go over to the fish tank to take a look?" | 8.3–14.5 s | 6.0–14.0 s, IoU 0.67 | 6.9–9.6 s, IoU **0.17** |

**Why it breaks answers.** In 7 of the 13 breaks, the tool cut a good answer too short. In the fish tank example it said the
man looks for two frames and "then steps out of the frame" at 9.6 s, while the correct answer runs to 14.5 s. Three became
too long, two moved to another moment, and one slipped just under 0.5.

**What we learned:**
- **Ten items show faults, not a winner.** +4 of 8 became +3 of 163.
- **Count what breaks.** "16 near-misses fixed" sounds good until you see the 13.
- **An action in the wrong place is easy to "find".** People walk and stand around in most of our videos, so a look at the
  wrong moment often shows something that fits the words.

**The decision:** hidden from the agent and from MCP, but still in the repo. Exact times are still the agent's biggest loss
(94 near-misses in 228 time questions), so the problem is open, not solved.

## Limits we can't remove

- **People disagree about edges.** Does "leaves the room" start at the first step, or at the door? UCA has one person's
  opinion. In our hand-check, 5 of 50 events had a start time 2 to 10 s too early.
- **One label, several actions.** "He walks in, takes the bag and leaves" is one UCA event. The tool must cover all of it.
- **Very long events.** Over 32 s, frames are more than a second apart. Look at the start and the end separately.

## Where it goes

This was the plan. Neither step uses it now: C was dropped, and E doesn't have the tool.

| Step | Who decides to use it |
|---|---|
| C, fixed script | code: always, after the first answer |
| E, agent | the planner: when a time matters and the captions are vague |

If C does as well as E, a fixed script is enough for the timing part.

## The five decisions (settled 2026-12-27)

| # | Question | Options | Decision |
|---|---|---|---|
| 1 | How to show frames | A, B, or test both | test both on 10 answers, keep the better one |
| 2 | Padding in step C | 4 s or 8 s | 8 s: the event is inside more often, and precision is still fine |
| 3 | What part of the picture | crop to people, as in `zoom_in`, or whole frame | whole frame: people come and go over a long range |
| 4 | If "not visible" | keep the first answer, or say "not found" | keep it in step C; the agent may search again |
| 5 | Frame budget | share `zoom_in`'s 96 frames, or its own | share it, so cost has one limit. That is 3 looks per question |

## Interview questions

Try to answer before reading the answer.

1. **Why ask for frame numbers instead of seconds?**
   We know the exact time of every frame, so the model only has to point at one. It can't misjudge the clock.
2. **Why is one frame per second enough?**
   Our main score is IoU 0.5. With both edges 2 s too wide, 94% of the events would still pass.
3. **The tool fixes 30 answers. What else do you need to know?**
   How many correct answers it broke, and how often it "finds" actions that aren't there.
4. **Why test it before building the agent?**
   If the agent then fails, we know whether the tool or the loop is to blame.
5. **Why hide the first guess from the vision model?**
   It would lean towards agreeing, and we'd be measuring the guess again.
