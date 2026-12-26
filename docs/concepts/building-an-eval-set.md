# Building an eval set: levels, trick questions, leakage, sample size

How do we find out whether the agent is better than plain RAG? We give both the same exam and compare the
scores. This page explains how to write that exam from the UCA annotations.

- Status: primer for Stage 6, written before any code. The five decisions were settled on 2026-12-23 (see the end).
- Build prompt: `docs/prompts/stage6-questions-prompt.md`
- Plan: `docs/plan-dec16-31.md` (Stage 6), `docs/design.md` (Phase 4)
- All examples and counts are from the **dev** split (`data/annotations/uca/dev_v1.json`).

## The words you need

| Word | Meaning |
|---|---|
| Ground truth (GT) | the answer we accept as correct; here, what UCA's annotators wrote |
| Item | one question plus its correct answer and where that answer came from |
| Dev / test split | dev is for practice and tuning (32 videos, 239 sentences); test is run once at the end (90 videos, 724 sentences) |
| Negative | a question whose right answer is "no" or "not found" |
| Leakage | the question gives away its own answer |

An item will look roughly like this:

```
question   When does the shirtless man push the shelves to the ground?
video      Vandalism036_x264
level      1
answer     18.2–25.2 s
source     the UCA sentence it was built from
```

## The three levels

UCA gives us sentences with times. From `Shooting039_x264`:

```
A    9.7–18.6 s   A man in gray clothes pointed a gun at the man in black clothes from behind, ...
B   18.6–22.1 s   The man in gray clothes pushed the man in black clothes back
C   22.6–26.1 s   The man in blue clothes shoots at the man in gray clothes.
```

| Level | Question | Correct answer | What it tests |
|---|---|---|---|
| 1. Find it | When does the man in gray push the man in black back? | 18.6–22.1 s | search |
| 2. What's next | What happens right after the man in gray pushes the man in black back? | C, 22.6–26.1 s | find B, then look after it |
| 2. Order | Does the man in blue shoot after the man in gray pushes the man in black? | yes | find both, compare times |
| 2. Order, swapped | Does the man in blue shoot *before* the man in gray pushes the man in black? | no | the same, but the answer is "no" |
| 3. Never happens | When does the dog walk around on the road? (from another video) | not found | not making things up |

RAG searches once and answers. That can be enough for level 1, so **the agent may not win there**. Level 2
needs a second look based on what the first one found, which is where a loop should help.

## Why we need trick questions

Suppose every order question had the answer "yes". A system that always says "yes" and never looks at the
video would score 100%.

```
100 questions, all "yes":              always-yes scores 100/100 = 100%
100 questions, 50 "yes" and 50 "no":   always-yes scores  50/100 =  50%
```

So we balance them. Level 3 does the same job for "find it" questions: without it, a system that always
invents an answer is never punished.

The opposite cheat exists too: a system that always says "not found" gets level 3 perfect. That is why we
always report both numbers: correct "not found" on level 3, and *wrong* "not found" on levels 1–2.

## Five ways a question goes wrong

**1. It matches several moments.** `Arrest051_x264` contains:

```
"A black car passed by."     73.8–82.2 s
"A car passed by."           98.8–103.6 s
"A red car passed by."      182.2–184.9 s
"Multiple cars passed by."  209.1–360.0 s
```

"When does a car pass by?" has at least four right answers. If only 98.8–103.6 s counts, a good answer is
marked wrong. 37 of the 239 dev sentences have 6 words or fewer, and many of those are this vague.

**2. The order isn't clear.** `RoadAccidents111_x264`, both at 15.6–18.0 s:

```
"Put down the roadblock"   and   "The roof of the red convertible is rising"
```

Neither comes "right after" the other. Of 207 neighbouring pairs on dev, 57 overlap and 150 don't. In 19 of
the 150, the next event starts more than 10 s later. Our captions cover almost every second, so the system
may report something in that gap that UCA left out, and be marked wrong for a good answer. So "what happens
next" only uses pairs at most 1 s apart (85 on dev, 235 on test).

**3. Swapping doesn't make it false.** In `Vandalism036_x264` the man pushes the shelves at 18.2–25.2 s,
and "continued to push the shelves" at 35.7–48.0 s. A question like "does he push the shelves after the man
in white leaves (25.2–26.7 s)?" is true, even though the first push came before. If an action repeats, a
swapped question can be accidentally true.

**4. "Never happens" actually happens.** Annotators don't write down everything. If we ask a street video
about "a car passes by" and mark "not found" as correct, we may be punishing a system that saw a real car.

**5. The question leaks or changes the answer.** An LLM rewrites the stiff UCA sentence into a natural
question. Two things can go wrong:

- **It changes the meaning.** "pushed the shelves" becomes "touched the shelves", which is true at other
  moments as well.
- **It gives hints.** "What happens at the end, when he pushes the shelves?" tells you where to look.

There is a quieter version: if the same model writes the captions and rewrites the questions, both may use
the same words, and search looks better than it is. Gemini writes our main captions, so a different model
should do the rewriting.

## Easy and hard "never happens" questions

Asked about the shop video `Vandalism036_x264`:

| Borrowed event | Difficulty |
|---|---|
| "There is a dog walking around on the road" | easy: there is no road |
| "Another man in a white apron entered and stood next to the man at the counter" | hard: there is a counter, and men walk in |

If all of them are easy, a high score tells us little. Hard ones are more useful, but more likely to be
accidentally true, so they need more checking.

## How a time answer is scored: IoU

Two time ranges rarely match exactly, so we measure how much they overlap:

```
IoU = time covered by both / time covered by either
```

True answer 18.2–25.2 s ("pushed all the shelves"):

```
answer 18–26 s:  both = 7.0 s, either =  8.0 s  → 7.0 / 8.0  = 0.88   correct at 0.5
answer 12–20 s:  both = 1.8 s, either = 13.2 s  → 1.8 / 13.2 = 0.14   wrong at 0.5
```

The plan scores at IoU ≥ 0.5 and ≥ 0.7.

**Watch out: our captions limit this score.** Captions cover fixed 8 s windows. If a system answers with
one window, then even the *best possible* window reaches:

| Needed | Dev events reachable with one window |
|---|---|
| IoU ≥ 0.3 | 89% |
| IoU ≥ 0.5 | 68% |
| IoU ≥ 0.7 | 24% |

Events come in all lengths: 36 of 239 are shorter than 4 s and 33 are longer than 16 s. One lasts 278 s
(`Arrest051_x264`), where a perfect 8 s answer scores 0.03. A system has to narrow or join windows to do
better. We settle the scoring in Stage 7, but the question file must keep the exact times.

## How many questions? The margin of error

A score from a sample is an estimate. For a score `p` over `n` questions, the 95% margin is about:

```
margin = 1.96 × sqrt(p × (1 − p) / n)

p = 0.6, n = 300:  1.96 × sqrt(0.24 / 300) = 0.055  → 60% ± 5.5 points
```

| Questions | Margin at 60% |
|---|---|
| 300 (planned level 1) | ± 5.5 points |
| 200 (planned level 2) | ± 6.8 points |
| 80 (planned level 3) | ± 10.7 points |
| 60 | ± 12.4 points |

Four times the questions only halves the margin. Two more things to know:

- **The real margin is wider.** Questions about one video are related: if its captions are bad, all of them
  suffer. So we resample whole videos, as in `judge-and-bootstrap.md`.
- **Comparing agent and RAG is easier than this looks.** Both answer the same questions, so we compare them
  question by question (paired), which usually gives a tighter margin on the difference.

## What this exam can't tell us

It measures **agreement with UCA's annotators**, not the truth. In `Stealing091_x264` the annotators wrote
that one man "hooked" another "with his feet while talking on the phone". No sentence mentions a theft, so
no question can ask about one, whatever the video seems to show. Checking 50 questions by hand tells us how
often the exam itself is wrong.

## The five decisions (settled 2026-12-23)

| # | Question | Decision |
|---|---|---|
| 1 | A question matches several moments | accept any match in that video; drop the very vague ones |
| 2 | What counts as "next" | the next annotated event that doesn't overlap and starts at most 1 s later (changed 2026-12-24) |
| 3 | Making sure it never happens | LLM check against the UCA sentences, plus a hand-check of a sample |
| 4 | Checking the rewrite kept its meaning | a second LLM call compares; the template text is kept too |
| 5 | How many questions (test) | 300 find / 200 order / 80 never happens; a smaller dev set |

- **The 200 order questions** are 140 "What happens next after A?" (answered with a time, so always saying
  "yes" doesn't help) and 60 "Did A happen before B?" (30 yes, 30 no). With 60 questions the margin is about
  ± 12 points, so the yes/no score is a rough check.
- **Haiku 5.5** writes the wordings, **Sonnet 5.5** checks them: on a small comparison Haiku rejected more good
  questions.
- **Each event is asked in three wordings** (added 2026-12-24): *easy* keeps UCA's details, *medium* is casual,
  *hard* is a few hurried words without clothing or colours, half of them with a spelling mistake. The event is
  the same, so a lower score comes from the wording. It doesn't shrink the margin of error: there are no new events.
- **Level 0** (added 2026-12-24) asks "did anything unusual happen?" and "was there a robbery?", because that is
  what someone with hours of footage asks first. Answers come from the UCF-Crime category of the video.
- **Every question names its video.** The exam doesn't test finding the right video among many.

## What the hand-check found (2026-12-26)

Harsh compared 50 test events with their videos: 35 keep, 6 fix, 9 drop. Details are in decision 0019.

- **5 had a start time that was too early.** Example: UCA says the police enter the supermarket at 31.9 s, but it
  is 34 s. A right answer still passes: IoU = (38.4 − 34) / (38.4 − 31.9) = 0.68.
- **10 (20%, somewhere between 11% and 33%) had a wrong answer or a bad question.** So even a perfect system
  would lose points.
- **Short wordings can break a "never" question.** "The man in the green coat and the man in gray left" never
  happens in `Vandalism032_x264`. Shortened to "two guys leave along road", it does.

The last one was our own mistake, so we checked all the other "never" events too, on test and dev.

## Interview questions

Try to answer before reading the answer.

1. **Why does a yes/no question set need swapped negatives?**
   Without them, always answering "yes" gets a perfect score, so the number says nothing about whether the
   system understood the order.
2. **Why not use the same model to write the captions and rewrite the questions?**
   It may use the same wording in both, which makes search look better than it would with real users.
3. **The agent scores 62% and RAG 58% on 200 questions. Is the agent better?**
   Not shown yet. Each score has a margin of about ± 7 points. Compare them question by question, resampling
   by video, and check whether the interval for the difference includes 0.
4. **You found that about 20% of your exam is wrong. Can you still use it?**
   Yes, for comparing two systems on the same questions, and if the error share is reported. The scores
   themselves are too low by an unknown amount, so they shouldn't be read as "the system is right X% of the time".
