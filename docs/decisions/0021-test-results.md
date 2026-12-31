# 0021: Test results: the agent against RAG

- **Date:** 2026-12-31
- **Status:** Done. The test questions below are used up: don't tune on them.
- **Systems:** A (`rag`) and E (`agent --tools all`, the main system) of decision 0017, both frozen before the run, with
  Gemini 3.8 Flash as planner and Gemini captions. E's agent, tool and reranker settings equal those of its dev check run.
- **Questions:** `eval/agent_test1000_v1.json`, 1,000 of the 1,788 in `eval/questions_test_v3.json` (0019).

## Why 1,000 questions

All 1,788 would have cost about $44 for A and E, over the budget. `scripts/pick_test_questions.py` picks **whole videos**
until they have exactly 1,000 questions, in the full set's shares of type, wording, yes/no answer and category. It uses a
seed and those counts, never an answer or a score. Result: 50 videos in the run, **40 videos (788 questions) held out** for the
user's own final testing.

B, C and D were not run on test.

## Results

Correct answers, one run per system. A time is right from IoU 0.5. Intervals: 95%, resampling whole videos.

| Type | Questions | A: RAG | E: main system | E - A, points | Clear? |
|---|---|---|---|---|---|
| find | 486 | 55 (11%) | **127 (26%)** | +14.8 [+10.0, +19.8] | yes |
| next | 210 | 27 (13%) | 39 (19%) | +5.7 [-1.3, +13.2] | no |
| order | 81 | **57 (70%)** | 50 (62%) | -8.6 [-18.7, -1.1] | yes, worse |
| was_there | 68 | 55 (81%) | 57 (84%) | +2.9 [-5.0, +11.1] | no |
| anything | 50 | 42 (84%) | 42 (84%) | 0.0 [-8.0, +8.0] | no |
| never | 105 | 102 (97%) | 97 (92%) | -4.8 [-11.1, +1.0] | no |
| **All** | 1,000 | 338 | **412** | **+7.4 [+4.2, +10.8]** | **yes** |

E fixed 124 of A's wrong answers and broke 50 right ones. The total mixes correct times with correct yes/no answers, so lead
with the types.

| | A: RAG | E: main system |
|---|---|---|
| Easy / medium / hard wording, correct of 294 each | 80 / 71 / 90 | 109 / 107 / 97 |
| Wrongful "not found" (find, next, order) | 47% | 22% (-25.1 points [-31.3, -19.5], clear) |
| Median time per question | 3.0 s | 27.9 s |
| Cost at the 2026 price | $1.49 ($0.0015 a question) | $23.49 ($0.0235 a question) |
| Cost at the 2027 price | $2.98 | $46.98 |

E's gain by wording: easy +9.9 [+4.4, +15.7], medium +12.2 [+7.3, +17.8], hard +2.4 [-2.1, +6.8] (not clear).

**It holds on new videos.** Dev scores weighted to this mix of types: A 33.2%, E 41.3%. Test: A 33.8%, E 41.2%.

## Where E fails

- **Imprecise times:** 197 of the 696 find and next answers overlap the right moment but stay under IoU 0.5.
- **Giving up:** 146 more were shown the right moment and still answered "not found".
- **Wrong moment:** 104. **Never shown the moment:** 83. The other 166 are right.
- **Step limit:** 430 questions reached the 8 steps; 27% of them are right, against 52% of the rest. RAG also does worse on
  those (20% against 45%), so they are harder. This doesn't show that more steps would help.
- **Order:** E said "yes" to 8 of the 39 "no" questions, A to none. But A says "no" to most order questions (it got 18 of the 42
  "yes" ones, E 19), so part of its lead is that habit.

## Limits

- **About 20% of the test questions are flawed** (hand-check in 0019, 95% interval about 11-33%, measured before the last
  fixes). Report it beside the scores.
- One run per system, so run-to-run changes aren't measured.
- D was not run on test: these results can't say what `zoom_in` alone adds. On dev that was not clear (0017).
- Test videos were looked at to repair questions. `Shoplifting037_x264` and `Normal_Videos_100_x264` were used in smoke
  tests of the tools (0019). Both are among the held-out videos, so neither is in these results. No setting was tuned on either.
- The run's `summary.md` files use the 2027 prices: their costs are double what was paid. Cached input is charged in full, so
  the real bill can be lower.
- The runs were made with uncommitted changes on top of `fe6fee2`; each `manifest.json` has the full settings.

## Runs

Under `runs/answers/`:

- A: `rag/gemini/gemini-3.8-flash/test/20261231-133222_fe6fee2`
- E: `agent-all/gemini/gemini-3.8-flash/test/20261231-134652_fe6fee2`
- `agent-all/gemini/gemini-3.8-flash/test/20261231-134418_fe6fee2` stopped before its first answer; ignore it.

```bash
uv run python -m anveshan.eval.compare_runs <A> <E>
```
