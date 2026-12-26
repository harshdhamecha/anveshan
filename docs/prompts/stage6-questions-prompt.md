# Stage 6: build the question set

**Goal:** `eval/questions_dev_v1.json` and `eval/questions_test_v1.json`, questions with known answers for comparing the agent with plain
RAG in Stages 7–9. Background: `docs/concepts/building-an-eval-set.md`. This stage writes questions only; it
doesn't run RAG or the agent.

## Settled decisions

1. **Several matching moments:** any matching moment counts as correct; very vague questions are dropped.
2. **"What happens next":** the next annotated event that doesn't overlap A and starts at most 1 s after it
   (changed 2026-12-24: in a longer gap our captions may report something UCA left out, and a good answer
   would be marked wrong). Order questions use the pairs with longer gaps.
3. **"Never happens":** an LLM check against the video's UCA sentences, plus a hand-check of a sample.
4. **LLMs:** Haiku 5.5 writes the wordings, Sonnet 5.5 checks them (it made fewer mistakes than Haiku on the
   2026-12-24 preview). Gemini isn't used because it writes the captions.
5. **Three wordings (2026-12-24)** of every event. All must pass, otherwise the event is replaced, so a
   difference in score can only come from the wording.
   - *easy:* a full description, with UCA's details.
   - *medium:* casual but correct, at most 85% as long as easy; the writer is told the limit.
   - *hard:* what a hurried user types: at most 8 words (10 for next, 14 for order) and 60% of easy, loose grammar, no
     clothing or colours (one is allowed if the question is too vague without it). Code adds a spelling mistake
     to half of them after the check; the clean text is kept.
   - UCA sentences of 8 words or fewer are not used: they leave no room for three different wordings.
6. **Level 0 (2026-12-24), "did anything happen?":** from the UCF-Crime category, no LLM. Every video gets
   "did anything unusual happen?" (yes for the 13 anomaly types, no for Normal). Every anomaly video also gets
   "was there a <its type>?" (yes), and each type is asked equally often where it's absent (no), never about a
   similar type (`confusable_categories`). Test: 216 questions, dev: 80. False alarms are reported separately.
7. **Sizes (events; three questions each):** below. Every question names its video, and only the answer within
   that video is scored.

| Type | Example | Answer | Test | Dev |
|---|---|---|---|---|
| L1 find | "When does A happen?" | time(s) | 300 | 100 |
| L2 next | "What happens next after A?" | time of the next event | 140 | 50 |
| L2 order | "Did A happen before B?" | yes / no, half each | 60 | 20 |
| L3 never | "When does X happen?", X from another video | not found | 80 | 30 |

## Rules

- **Pairs (L2):** neighbouring events, sorted by start time, that don't overlap. A pair is used once. If two
  events start together right after A, both are accepted as "next".
- **Order questions:** the "no" half is made by swapping A and B.
- **Never happens (L3):** borrow the sentence from another video in the same split. Half come from the same
  category (harder), half from a different one (easier). Label which.
- **Spread:** take questions from the videos in turn, so long videos don't dominate. Fixed seed.
- **No leaks:** the rewriter never sees times, or the event that answers a "next" question. It must not add
  details or hints.
- **Splits never mix.** Prompts are tuned on dev only.

## Steps

**1. Templates (free).** `src/anveshan/eval/questions.py` turns UCA sentences into template questions.
Tests cover overlaps, ties, swaps, balance, split separation and same seed → same output.

**2. Wordings.** One call each. Prompts: `docs/prompts/question_{easy,medium,hard}_v1.md`. Code checks length and
form before the paid check.

**3. Check.** One call per question. It sees the template, the rewrite and all of the video's UCA sentences
(no times), and answers two things. Prompt: `docs/prompts/question_check_v1.md`.

- *Does the rewrite mean the same as the template?* If no: up to two more tries, then drop the event. The
  rewriter is only told a general reason, because the checker's comment could name the answer.
- *Which UCA sentences does each event in the question match?*

| Type | What happens with the matches |
|---|---|
| L1 | the original must match; other matches become accepted answers; more than 3 → drop as too vague |
| L2 | A (and B, for order) must match only its own sentence, otherwise drop: a repeated event makes "next" and "before" unclear |
| L3 | any match → drop |

Dropped questions are replaced by the next candidate. Report how many were dropped, and why. If a type runs
out of candidates, report the shortfall; don't loosen a rule to fill it.

**STOP 1 (about 20 dev questions, all types).** Show for each: UCA sentence, template, rewrite, matches,
answer. Include any dropped ones. The user marks each good or bad, and answers 3 quiz questions. Report the
measured cost per call and the estimate for the full set. **Wait for the user's OK.**

**4. Full set, one split at a time (2026-12-24).** `build dev` writes `eval/questions_dev_v1.json` (now v6: bad events removed, "next" redone); the user reviews a
sample. Only then, with a separate OK, `build test` writes `eval/questions_test_v1.json`.

**STOP 2 (user hand-check, 50 test questions; page: `uv run python -m anveshan.eval.question_review_page eval/questions_test_v2.json`).** 20 find, 12 next, 8 order, 10 never. A local page shows each
question, its answer and the video at that time; the "never" ones need a look through the whole video, since
UCA can miss events. Verdicts: keep, fix or drop. Checking test *questions* is fine; no system's answers are
looked at.

**5. Close (done 2026-12-26: test v3, dev v6, decision 0019).** Apply the verdicts as `eval/questions_test_v3.json` (v2 = fixes from reading all events, 2026-12-26) (v1 is never edited). Report the share of bad
questions with its margin. If one kind of mistake repeats, discuss fixing the generator before going on.
Write decision record 0019 and update the primer.

## One item

```json
{"id": "next-...-hard", "event_id": "next-...", "split": "dev", "video": "Abuse037_x264", "level": 2,
 "type": "next", "wording": "hard", "question": "...", "template": "...",
 "answer": {"kind": "time", "spans": [[8.4, 25.3]]},
 "source": {"sentence_ids": [0, 1], "gap_s": 0.2}}
```

Other answers are `{"kind": "yes_no", "value": "no"}` and `{"kind": "not_found"}`. The file header records the
seed, models, prompt versions, git hash and counts.

## Constraints

- All values (sizes, seed, model, the limit of 3 matches) go in a new `eval.questions` block in
  `configs/default.yaml`.
- Reuse from `eval/judge.py`: the Anthropic client, retries, caching and cost logging. Model prices come from
  the existing `judge.models` entries.
- Print a cost estimate before every paid run and ask for `--yes` above the configured limit. Expected total: about $6.60
  (measured on the 2026-12-24 preview: $0.0085 per event kept).
- No commits unless the user asks.

**Done when:** v1 and v2 exist, counts match the table (or shortfalls are reported), yes/no is balanced in
v1, tests and `ruff check` pass, and 0019 is written.
