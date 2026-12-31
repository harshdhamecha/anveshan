# 0017: The agent: LangChain's loop, our limits, captions plus zoom_in

- **Date:** 2026-12-30 (RAG and scoring settled 2026-12-26, the final agent 2026-12-29)
- **Status:** Accepted and applied: `src/anveshan/agent/`, `agent:` in `configs/default.yaml`,
  `docs/prompts/agent_v2.md`, `docs/prompts/tools_v4.md`. The results here are on dev; the test results are in 0021.
  Sonnet as the agent's planner was measured on all dev questions: no gain in total, and it
  invents more events. Gemini stays the main planner (decided 2026-12-30).
- **Build prompts:** `docs/prompts/stage7a-rag-prompt.md`, `docs/prompts/stage7b-agent-prompt.md`.
- **Explainers:** `docs/concepts/` `rag-baseline-and-scoring.md`, `how-an-agent-loop-works.md`,
  `finding-exact-times.md`, `agents-in-production.md`.

## Context

The project's main question is whether an agent, which picks its own steps, beats plain RAG, which searches once and
answers once. To know *which part* earns its cost, we built up in steps and measured each one on the same questions
(0019), the same Gemini captions and the same planner, Gemini 3.8 Flash.

| | System | What it is |
|---|---|---|
| A | `rag` | top 10 captions from search, one answer |
| B | `all_captions` | every caption of the video, one answer. A control for our short videos, not a product design |
| C | `rag_timed` | A, then `find_boundaries` on its answer. **Dropped** before it was run as a system |
| D | `agent --tools captions` | the agent with `search_events`, `get_timeline`, `list_tracks` |
| **E** | `agent --tools all` | **D plus `zoom_in`. The main system** |

## Decision

### Answer format and scoring (Stage 7a)

- **One format for every system:** `reason`, `evidence`, `kind` (`time`, `yes_no`, `not_found`), and the time or the
  yes/no. The reason and evidence come first, so the model says what it relies on before it commits.
- **Code checks it:** the time lies inside the video, and every cited handle was really shown. A bad answer goes back
  once with the reason; a second bad one counts as `invalid`.
- **A time is right from IoU 0.5.** With several correct moments, the best match counts.
- **"Not found" on a yes/no question is wrong**, and counts as a refusal.
- **RAG** uses prompt v2, the top 10 captions and the reranker. Going from 5 to 10 captions was kept; the five
  changes tried after that (three prompts, rules for the times, more thinking) were not.

### The loop

- **LangChain's `create_agent`** runs the loop. Our code is two middleware classes around it (`middleware.py`):
  one around each planner call, one around each tool call.
- **The final answer is one more tool.** So at every step the planner must call a tool or answer; it can't drift into
  loose text.
- **The planner sees** the video's length, the question and the tool results. Never the video id, because it names the
  crime (`Abuse037`).

### Limits and guardrails

| Rule | Setting | What happens |
|---|---|---|
| Steps | 8 planner calls | the 8th can only answer; "not found" is allowed |
| Input tokens, summed over the steps | 60,000 | the same |
| Output per planner call | 4,096 tokens | the reply is cut off. One reply once ran on to 16,384 tokens ($0.06) |
| Time per question | 180 s | our failure, not a wrong answer |
| Zoom | 4 looks and 96 frames per question | the tool says the budget is used up |
| Same call twice | | not run again; the planner is told which step has the result |
| Several calls in one step | | run one after the other, in the order asked |
| A server is down | | the question stops and isn't scored; the planner never sees it |
| Text inside captions | | stays in the tool message; the prompt says it is data, not instructions |

Every step is saved to disk with its text, tokens, cost and time (`eval.show_trace` prints one question as a story).

## Results

357 questions on the 20 check videos, which were never used for tuning. One run per system.

| System | Right | Cost per question | Median time |
|---|---|---|---|
| A: RAG | 126 (35%) | $0.002 | 2.4 s |
| B: all captions | 128 (36%) | $0.002 | 3.2 s |
| D: agent, captions only | 140 (39%) | $0.014 | 18.6 s |
| **E: agent with `zoom_in`** | **147 (41%)** | $0.022 | 34.0 s |

| Comparison | Points | 95% interval | Fixed / broken | Clear? |
|---|---|---|---|---|
| E over A | +5.9 | +1.8 to +10.2 | 35 / 14 | yes |
| E over B | +5.3 | +1.3 to +10.0 | 34 / 15 | yes |
| D over B | +3.4 | −0.3 to +7.7 | 26 / 14 | no |
| E over D | +2.0 | −1.9 to +5.6 | 29 / 22 | no |

| Type (questions) | A | B | D | E |
|---|---|---|---|---|
| find (165) | 22 | 23 | 31 | 32 |
| next (63) | 5 | 4 | 12 | 13 |
| order (27) | 15 | 15 | 14 | 17 |
| was_there (31) | 21 | 21 | 22 | 22 |
| anything (20) | 15 | 15 | 15 | 15 |
| never (51) | 48 | 50 | 46 | 48 |
| *Wrongful "not found", of 255* | *46%* | *46%* | *21%* | *17%* |

What this says:

1. **More captions don't help; choosing the next step does.** B sees everything and ties with A. The agent's clearest
   gains are on "what happens next" (E 21%, A 8%, B 6%) and on refusing less.
2. **The gain on "find" isn't proven** at IoU 0.5 (E over A +6.1 points, −2.3 to +14.2), though its mean IoU is
   clearly higher (0.26 against 0.17).
3. **It costs about 15 times as much as RAG** and takes about 14 times as long.

### E on all dev questions (2026-12-30)

E also ran on the 220 tuning questions it hadn't seen, with the check run's settings. With the 40 from development that makes
all 260 tuning questions, and with the check run all 617.

| Right | Tuning (260) | Check (357) | All (617) | E's lead on all, points |
|---|---|---|---|---|
| RAG, Gemini | 95 | 126 | 221 (36%) | +7.8 [+4.0, +11.9] |
| RAG, Sonnet | 106 | 136 | 242 (39%) | +4.4 [+1.3, +7.6] |
| **E, Gemini** | **122** | **147** | **269 (44%)** | |

- **Tuning confirms the check result:** E over Gemini's RAG +10.4 points [+3.6, +18.1]; on the 220 new questions alone +10.5
  [+3.5, +18.7], so the 40 used in development don't explain it.
- By type, all 617: find 80 of 294, next 21 of 114, order 33 of 51, was_there 36 of 48, anything 24 of 32, never 75 of 78.
- On the 220: 100 right, none invalid, 97 hit the step limit, median 55 s, $5.23 ($0.0238 a question).

### Does zooming help?

On ordinary questions, not clearly. On details that captions leave out, yes. We made 20 yes/no questions about such
details (`eval/questions_detail_dev_v1.json`, tuning videos): **D 7, E 16 of 20.** On the 19 where the user's answer
agreed with the draft: D 7, E 15 (+42 points, +24 to +61).

The set was made to favour E. It shows *where* zooming helps, not that E is better overall. **E is the main system for
this reason**, and because it was no worse than D elsewhere. That was the user's decision.

### Sonnet as the planner (Part F)

E with Sonnet 5.5 (medium effort, through Claude Code) on the 40 development questions. Same prompt, tools, captions and
8-step limit. Zooms still go to Gemini.

| On the 40 | Right | find (16) | next (8) | order (4) | never (6) | Mean IoU | Near-misses | Wrongly refused | Steps, median | Looks | Hit the step limit | Time, median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RAG, Gemini | 18 | 4 | 1 | 1 | 6 | 0.25 | 7 | 11 | 1 | | | 2.6 s |
| RAG, Sonnet | 19 | 5 | 0 | 2 | 6 | 0.26 | 14 | 2 | 1 | | | 7.4 s |
| All captions, Gemini | 19 | 6 | 0 | 1 | 6 | 0.28 | 8 | 10 | 1 | | | 2.3 s |
| D, Gemini, two runs | 25, 22 | 9, 5 | 2, 3 | 2, 2 | 6, 6 | 0.36, 0.30 | 7, 9 | 4, 4 | 5–6 | | 9, 12 | 21–25 s |
| E, Gemini | 22 | 7 | 2 | 1 | 6 | 0.36 | 8 | 6 | 6.5 | 73 | 13 | 30.1 s |
| **E, Sonnet** | **22** | 6 | 2 | 2 | 6 | 0.32 | 9 | 2 | 3 | 30 | 8 | 9.4 s |

(All got 3 of 3 on `was_there` and `anything`.)

- **No difference in right answers:** 1 fixed, 1 broken against E with Gemini. The same system repeated moved by 3, so 40
  questions can't show a small difference either way.
- **Sonnet works more directly:** half the steps, fewer looks, and 2 of 30 looks unclear against 20 of 73. It refuses less,
  but the answers it gives instead are mostly near-misses.
- **A better planner doesn't fix the times.** That is the same loss as before.
- **Cost:** $0.002 a question for the zooms, plus Claude plan usage: about 26,000 input tokens a question as Claude Code counts
  them, not counting re-asked steps. What it would cost through the API was not measured.
- Differences to Gemini that we can't remove: one tool call per step, and no thinking carried between steps. It has its own
  token limit (200,000), because Claude Code reports far more tokens per step.

**The first run is not a result** (`20261230-120653_639ea50`, also 22 right). Sonnet called our tools directly, Claude Code
refused, and Sonnet took its tools for broken and guessed, with nothing in our log. We noticed because its reasons said "zoom
check was not possible". Fixed with prompt `claude_tools_v2` and a check: when a direct call is followed by a *different*
reply, the step is asked again. 32 of the 40 answers were made with a stricter form of that check, the other 8 with this one.

**All dev questions** (615 of 617; 2 tuning questions failed because Sonnet kept calling our tools directly). On the 357 check
questions:

| | Right | find (165) | next (63) | order (27) | never (51) | Near-misses | Wrongly refused |
|---|---|---|---|---|---|---|---|
| RAG, Gemini | 126 | 22 | 5 | 15 | 48 | 59 | 46% |
| RAG, Sonnet | 136 | 40 | 8 | 14 | 37 | 98 | 10% |
| E, Gemini | **147** | 32 | **13** | 17 | **48** | 95 | 17% |
| E, Sonnet | 143 | **42** | 10 | **19** | 34 | 97 | **6%** |

- **E with Sonnet against E with Gemini: −1.1 points (−6.3 to +3.3).** No difference in total, but a clear one in kind: "find"
  +6.1 (+0.6 to +12.4), "never" −27.5 (−41.2 to −14.8). Sonnet gave a time for 17 of 51 events that don't happen; Gemini for 3.
- **The totals depend on the mix of questions.** One in seven is a "never" question here. Footage where most questions have no
  answer would favour Gemini more.
- **The agent also helps Sonnet, but less:** +3.3 points over Sonnet's RAG on all dev (+0.7 to +6.0), +2.0 on check alone
  (−1.4 to +5.1). E with Gemini gained 5.9 over Gemini's RAG on check.
- Tuning questions: E with Sonnet 118 of 258, Sonnet's RAG 106 of 260, Gemini's RAG 95, E with Gemini 122 of 260.
  On the 258 both answered, E with Gemini against E with Sonnet: +1.2 points (−4.7 to +6.9), again no difference.
- Zooms cost $1.13 for both parts. Not explored: a prompt that makes Sonnet refuse more. It would have to be tuned on the tuning
  videos only.

## Tried and not used

| What | Result | Why not |
|---|---|---|
| `find_boundaries`, an exact-times tool, alone on 163 saved answers | 16 fixed, 13 broken (+1.8 points, −3.7 to +8.9). In 21 of 29 ranges far from the event it still "saw" the action | no clear gain. Built, but hidden from the agent and MCP |
| C, RAG plus that tool | not run | depends on it |
| `agent_v3`: a stricter rule for `zoom_in` | 23 of 40, against 22 | below the +3 we had agreed on |
| `agent_v4` + `tools_v5` + `look_again`: look at the whole picture when a crop isn't enough | details 18 of 20, the 40 at 21 | it then used the whole picture in 56 of 67 looks, also where the crop is better |
| Several agents, or a checker agent | not built | cost |

Quote **16 of 20** for the final E. The 18 belongs to the version we didn't keep.

## Known limits

- **Times are the biggest loss.** Of E's 228 time questions, 45 are right and 94 are near-misses (right area, IoU under
  0.5). Only 9 never saw the right moment, so search isn't what holds it back.
- **139 of 357 questions hit the 8-step limit.** 32% of those were right, against 47% of the others. Harder questions
  also take more steps, so this doesn't show that the limit causes it. A higher limit hasn't been tested.
- **Runs differ.** The same system on the same 40 questions gave 25, then 22 (with a prompt that is identical for D).
  The check results are one run each, and the intervals cover the choice of videos, not this.
- **The same model writes the captions and does the zooming**, so a look can repeat a caption's mistake.
- **"Never" questions didn't improve.** D was clearly worse than B there (46 against 50); E is at RAG's level (48).
- **Error in the questions:** about 20% of the hand-checked test questions were bad before the fixes (0019).
- One planner, one caption set, short videos. The check questions are now used up: totals only, no more tuning on them.

## Measured costs

At the introductory price of $0.75 / $3.75 per million tokens (in / out). **It doubles after 2026-12-31.** Cached input
is charged in full here, and Gemini had 27% of E's input cached, so the real bill may be lower.

| Work | Estimated per question | Measured per question | Questions | Total |
|---|---|---|---|---|
| B, tuning and check | $0.002 | $0.0022 | 617 | $1.36 |
| `find_boundaries` alone, two runs | $0.003 | $0.0053 | 190 (+10 twice) | $1.23 |
| D on the 40, twice | $0.010–0.015 | $0.0125–0.0145 | 80 | $1.09 |
| E on the 40, three versions | $0.015–0.025 | $0.019–0.022 | 120 | $2.52 |
| Detail questions, D once and E twice | not planned | $0.014–0.015 | 60 | $0.87 |
| D, check | $0.010–0.015 | $0.0137 | 357 | $4.90 |
| E, check | $0.015–0.025 | $0.0224 | 357 | $8.01 |
| **Stage 7b** | | | | **about $20** |
| E, the other tuning questions (after 7b) | $0.0224 | $0.0238 | 220 | $5.23 |

Of E's cost, 77% is the planner and 23% the zooms.

## Consequences

- `--system agent` runs E unless told otherwise. `find_boundaries` stays on the registry's `trial` surface.
- The next thing to work on is times, not search. It should be tested on the tuning videos only.
- `captioning.gemini.price_*_per_mtok` and `eval.harness.usd_per_question` hold the prices from January 1, 2027 (changed on
  2026-12-31). Runs before that were billed, and reported, at half.
- Stage 7c adds planning, context handling, memory and the local planner (0020).

## Runs

Under `runs/answers/<system>/gemini/gemini-3.8-flash/dev/`:

| | Check (357) | The 40 | Details (20) |
|---|---|---|---|
| A `rag` | `20261227-022237_b97a33a` | from `20261226-205515_b97a33a` | |
| B `all_captions` | `20261228-134756_bb38483` | from `20261227-085913_bb38483` | |
| D `agent-captions` | `20261228-134756_bb38483` | `20261228-124758` + `-130009`, repeat `-133203` | `20261228-163124_bb38483` |
| E `agent-all` | `20261229-174324_bb38483` | `20261228-131023_bb38483` | `20261228-163124_bb38483` |

E with Sonnet, the 40: `agent-all/sonnet/gemini-3.8-flash/dev/20261230-121201_639ea50`;
check `20261230-123738_639ea50`; tuning `20261230-130516_639ea50`.
E's versions we didn't keep: `20261228-133203` (`agent_v3`), `20261229-150536` and `20261229-150538` (`agent_v4`).
E on the other 220 tuning questions (`eval/agent_dev220_v1.json`): `20261230-195040_639ea50`.
`find_boundaries`: `runs/boundaries/all/strip/20261227-093952_bb38483`, first 10 items in
`runs/boundaries/first/strip-labelled/20261227-090147_bb38483`.
