# The RAG baseline and how we score answers

Stage 7a builds two things: the simple system the agent has to beat (RAG), and the program that marks the exam.

- Status: primer for Stage 7a, written before any code. The five decisions were settled on 2026-12-26 (see the end).
- Build prompt: `docs/prompts/stage7a-rag-prompt.md`
- Plan: `docs/plan-dec16-31.md` (Stage 7a), `docs/design.md` (Phases 3 and 6)
- The exam itself: `building-an-eval-set.md`
- All numbers are from the **dev** split: `eval/questions_dev_v5.json` and the Gemini captions, all windows.

## The words you need

| Word | Meaning |
|---|---|
| RAG | retrieval-augmented generation: search first, then let an LLM answer from what was found |
| Baseline | the simple system we compare against |
| Structured answer | an answer in fixed fields, so code can score it |
| Temporal IoU | how well two time ranges match, from 0 to 1 |
| Recall@1 at IoU 0.5 | share of questions where the system's one answer has IoU ≥ 0.5 |
| Ceiling | the best score possible under a rule, if every choice were perfect |
| Wrongful refusal | saying "not found" when the event did happen |
| Harness | the program that runs all questions and saves answers, scores and cost |
| Trace | the record of one question: the search, what came back, what the LLM said |

## What RAG does

```
question → one search → top 5 captions → one LLM call → one structured answer
```

It can't search again, and it can't look at the video. The agent (Stage 7b) can do both. RAG uses the same
search function as the agent's tool (`tools.search.search_hits`), so a difference in score can't come from a
different search.

### Where RAG should struggle

`Vandalism036_x264`: "what happens after guy throws itrm to ground"

```
14.3–18.2 s   the throw                  ← what the question describes
18.2–25.2 s   he pushes the shelves      ← the correct answer
```

Search looks for text like the question, so it looks for the throw. The answer is the event *after* it, which
the question never describes. RAG only gets it right if that event also lands in the top 5. An agent can find
the throw, then ask for the timeline after it.

## The structured answer

```
{"kind": "time", "start_s": 18.0, "end_s": 26.0, "evidence": ["E3"], "reason": "..."}
{"kind": "yes_no", "value": "no", "evidence": ["E1", "E4"], "reason": "..."}
{"kind": "not_found", "reason": "..."}
```

RAG and the agent must use the same format, or we'd be comparing formats. The system isn't told the question's
level or type, because a real user wouldn't say it either.

## Temporal IoU

```
IoU = time covered by both / time covered by either
```

The true answer is 18.2–25.2 s:

| Answer | Both | Either | IoU | At 0.5 | At 0.7 |
|---|---|---|---|---|---|
| 18–26 s | 7.0 | 8.0 | 0.88 | correct | correct |
| 12–20 s | 1.8 | 13.2 | 0.14 | wrong | wrong |
| 18–50 s | 7.0 | 32.0 | 0.22 | wrong | wrong |

The last row matters: the answer contains the whole event and still fails. IoU punishes answers that are too
long, so "somewhere in the video" can't win.

**Several correct moments.** "When does the shirtless guy knock the shelves over?" has two: 18.2–25.2 and
35.7–48.0 s. We can compute the IoU with each and keep the best one (decision 3).

## One window, several windows, or free times?

Captions come from fixed windows: 8 s long, starting every 6 s (0–8, 6–14, 12–20, 18–26, ...). Real events
start and end anywhere. So how should the LLM give its answer?

### Why one window isn't enough

A window is always 8 s. If an event is much longer or much shorter, the best window still fits badly.

**Too long.** `Explosion011_x264`, traffic moving through the scene, 0.0–52.3 s:

```
one window, 0–8 s        IoU = 8.0 / 52.3 = 0.15
nine windows joined      IoU = 1.00
```

**Too short.** `Vandalism036_x264`, a man leaves the shop, 25.2–26.7 s (1.5 s):

```
one window, 24–32 s      IoU = 1.5 / 8.0  = 0.19
two windows joined       longer still, so worse
```

Joining fixes long events. It can't fix short ones, because no answer can be shorter than one window. For a
1.5 s event, IoU 0.5 needs an answer of at most 3 s.

### The ceilings

For each of the 137 dev events with a time answer (98 "find it", 39 "what's next"), we take the best answer
each rule allows, knowing the truth:

| Rule | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|
| One window | 74% | 29% |
| One window, or two neighbours joined | 82% | 53% |
| Any run of neighbouring windows, joined | 93% | 68% |
| Joined, cut at the early / middle / late marks | 99% | 93% |
| Free times, to the nearest second | 100% | 100% |

- **A ceiling is not a score.** It says how good a perfect chooser could be. The real system will be lower.
- For "find it" alone, one window reaches 80% at IoU 0.5. The other 20% fail even with the best window.
- Even with free times, exact IoU 1.0 is rare. We don't need it: the pass marks are 0.5 and 0.7.

### Where would the LLM get a finer time from?

It never sees the video, only captions. But each caption carries a rough position inside its window:

```
E2   24.0–32.0 s (early)  a person in a white t-shirt and dark pants walks toward the store entrance and exits outside
```

"Early" means the first third, 24.0–26.7 s. For the man leaving at 25.2–26.7 s that gives:

```
IoU = 1.47 / 2.70 = 0.54      (the whole window gave 0.19)
```

**It can also hurt.** The shelves caption is "18.0–26.0 s (early)", but the pushing lasts until 25.2 s:

```
first third, 18.0–20.7 s     IoU = 0.34
whole window, 18.0–26.0 s    IoU = 0.88
```

So "always cut to the third" is a bad rule. The LLM has to judge from the text: leaving through a door is
short, wrecking a shop isn't. That needs free times. Free times still allow whole or joined windows; they just
don't force them.

The risk is false precision: the LLM can invent an exact-looking time. Two checks:

- It must name the captions it used, so we can see whether the time fits them.
- The harness also scores the whole windows of those captions. If that scores better than the LLM's own times,
  free times are hurting and we go back to joined windows.

## Scoring each kind of question

Dev has 632 questions:

| Level | Questions | Correct answer | Score |
|---|---|---|---|
| 0. Anything unusual? | 32 | yes / no | average of "yes" accuracy and "no" accuracy |
| 0. Was there a robbery? | 48 | yes / no | the same |
| 1. Find it | 294 | time | Recall@1 at IoU 0.5 and 0.7, mean IoU |
| 2. What's next | 117 | time | the same |
| 2. Order | 51 | yes / no | average of "yes" and "no" accuracy |
| 3. Never happens | 90 | not found | correct not-found rate |

**Why average "yes" and "no" accuracy?** For "anything unusual?", 24 of 32 answers are "yes":

```
always says "yes":   plain accuracy = 24/32 = 75%
                     averaged       = (100% + 0%) / 2 = 50%, the same as guessing
```

**Why report two "not found" numbers?** Each one alone can be cheated:

| System | Correct not-found (level 3) | Wrongful refusals (levels 1–2) |
|---|---|---|
| always "not found" | 100% (looks perfect) | 100% (useless) |
| never "not found" | 0% | 0% (looks perfect) |

## Spelling mistakes

70 of the dev time questions have a deliberate mistake ("when guy thtows item off counter"). RAG searches with the
question as written, so does search still work? How often the right moment is in the top 5, for the same 70 questions
with and without the mistake:

| Captions | Search | With mistake | Corrected |
|---|---|---|---|
| Gemini | reranker on | 57 | 59 |
| Gemini | reranker off | 55 | 58 |
| Qwen x2-v2 | reranker on | 49 | 52 |
| Qwen x2-v2 | reranker off | 47 | 50 |

A mistake costs 2–3 questions out of 70: small, but always in the same direction. We don't correct spelling for RAG. The
agent writes its own search queries, so it can fix mistakes itself, and that is a fair advantage to measure.

## Finding out why an answer was wrong

For time questions, the harness also records whether any of the 5 captions came from the right moment:

| Right moment in the top 5? | Answer correct? | What went wrong |
|---|---|---|
| no | no | search missed it, or no caption describes it |
| yes | no | the LLM chose the wrong caption, or gave bad times |
| yes | yes | nothing |

Without this, "RAG scored 45%" doesn't tell us what to fix. The traces hold the details for Stage 8.

A server that is down is not a wrong answer. Those questions are listed as failed and run again.

## How far to trust the dev numbers

Each event is asked in three wordings, so 294 "find it" questions are only 98 events. Rough 95% margins at a
score of 60%, counting events:

| Type | Events | Margin |
|---|---|---|
| Find it | 98 | ± 10 points |
| What's next | 39 | ± 15 points |
| Never happens | 30 | ± 18 points |

Dev is for finding bugs and big differences. Small ones need the test set and the paired bootstrap
(`judge-and-bootstrap.md`).

## The five decisions (settled 2026-12-26)

| # | Question | Options | Decision |
|---|---|---|---|
| 1 | Main time score | IoU 0.3, 0.5 or 0.7 | 0.5, with the other two beside it |
| 2 | How the LLM gives times | one window / joined windows / free times | free times, plus the captions it used |
| 3 | Several correct moments | best match / must find all | best match |
| 4 | "Not found" on a yes/no question | wrong / left out | wrong, and also counted as a refusal |
| 5 | Can RAG zoom into the video? | yes / no | no; later also run the agent without zoom, to separate the loop from the zoom |

## Interview questions

Try to answer before reading the answer.

1. **Why can't joining windows reach 100% at IoU 0.5?**
   Joining only makes answers longer. An event under 4 s needs an answer shorter than 8 s, and no window is.
2. **An answer contains the whole event but scores 0.22. How?**
   It is far too long. IoU divides by all the time covered by either range, so extra time lowers it.
3. **Why must RAG and the agent share the same search function?**
   So a difference in score comes from the loop and the extra tools, not from a better search.
4. **A system gets 100% on "never happens" questions. Is it good?**
   Can't tell yet. Check wrongful refusals: it may be saying "not found" to everything.
