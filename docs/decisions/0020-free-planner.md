# 0020: Gemma 4 12B is the free (local) planner

- **Date:** 2026-12-27
- **Status:** Decided for Stage 7c. Measured on the RAG baseline; as the agent's planner on all dev questions
  (2026-12-30, below): it finds more moments than its own RAG. With yes/no questions held
  to "yes" or "no" for both, the agent is clearly better than its RAG on the tuning questions; not confirmed on others.
- **Number:** 0017 stays reserved for the Stage 7 agent decision.

## Context

We want to show how close a free model on our own GPU (RTX 5070 Ti, 16 GB) gets to the paid planners. Until now
the local planner was Qwen3-VL-8B, chosen because one model could then plan and zoom.

## Decision

`google/gemma-4-12B-it-qat-w4a16-ct` (Google's own 4-bit version), thinking off: planner `gemma4` in
`configs/default.yaml`, served with `serving/serve.sh gemma4-text`. Gemini stays the development planner.

## Evidence

All 617 dev questions (tuning and check videos), prompt v2, top 10, the same saved Gemini captions for every
planner. "Find" and "next" count from IoU 0.5.

| | Sonnet 5.5 | Gemini 3.8 Flash | Gemma 4 12B | Qwen3-VL-8B | Qwen3.5 9B |
|---|---|---|---|---|---|
| Find | 26.5% | 18.0% | 14.6% | 14.6% | 12.6% |
| Next | 11.4% | 7.0% | 7.0% | 5.3% | 7.0% |
| Never: correct "not found" | 78% | 96% | 95% | 92% | 92% |
| Wrongful "not found", levels 1-2 | 9% | 43% | 49% | 49% | 52% |
| All questions correct | 242 | 221 | 189 | 178 | 176 |

**Gemma against Qwen3-VL-8B** (paired, videos resampled):

- Finding moments: a tie. Find +0.0 points [-5.6, +5.8], next +1.8 [-1.1, +5.6]. Wrongful refusals: also a tie.
- Level 0 questions whose answer is "no" (32 questions): 78% against 50%, +28 points [+6, +52]. The only clear
  difference in accuracy.
- Reliability: 0 invalid answers and 3 retries, against 11 and 27. Slowest question 9.9 s, against 29.9 s;
  the median is slightly slower (3.0 s against 2.4 s).

So Gemma is chosen for reliability and fewer false "yes" answers, not for finding more moments.

**gpt-oss-20b** was also a candidate, but doesn't fit: 13.8 GiB once loaded, out of memory with every setting tried in vLLM. It does run in llama.cpp (last section before Runs).

## Consequences and open points

- Gemma as planner and Qwen3-VL for `zoom_in` don't fit on the GPU together. An all-local agent needs either Gemma
  for zoom too (it reads images; untested here) or Qwen3-VL for both. To settle in Stage 7c.
- Tool calling works (below). If Gemma still proves too weak as the agent's planner, Qwen3-VL-8B is the fallback, at
  little cost in RAG accuracy.
- The prompt was chosen with Gemini, so the local models may do better with their own.

## First check as the agent's planner (2026-12-30)

The first 10 of the 40 development questions, captions only (`--tools captions`), served with `gemma4-agent`. **Search ran
without the reranker** (`--no-rerank`), so this is not a fair comparison with Gemini, and 10 questions are too few to
rank anything. The fair run on all 40 follows.

| Same 10 questions | Right | Invalid answers | Hit the 8-step limit |
|---|---|---|---|
| RAG, Gemini / Gemma | 5 / 5 | 0 / 0 | |
| Agent, Gemini, two runs | 8, 6 | 0, 0 | 4, 4 |
| Agent, Gemma, first run | 2 | 6 | 9 |
| **Agent, Gemma, answer format enforced** | **5** | 0 | 9 |

- **It can call tools:** 68 calls in each run, no tool errors.
- **The invalid answers were our setup.** vLLM ignores "you must call this tool" for Gemma, so nothing held the answer to
  the format. `LocalPlanner` (`agent/local.py`) now makes the server write the forced last answer in RAG's format.
- **It doesn't know when to stop:** 9 of 10 questions ran to the limit, often re-reading almost the same stretch of video.

## All 40 with the reranker (2026-12-30)

Gemma and the reranker do fit on the GPU together with smaller limits (14.2 GB used): start `gemma4-agent`, then
`reranker-small`. The small reranker gives the same scores as the original (610 saved scores, largest difference 0.016).
Same prompt, tools (captions only), captions and 8-step limit as Gemini.

| On the 40 | Right | find (16) | next (8) | order (4) | yes/no (6) | never (6) | Wrongly refused | Steps, median | Hit the step limit | Time, median |
|---|---|---|---|---|---|---|---|---|---|---|
| RAG, Gemma | 19 | 5 | 1 | 1 | 6 | 6 | 10 | 1 | | 3.0 s |
| **Agent, Gemma** | **18** | 7 | 1 | 1 | 4 | 5 | 3 | 8 | 36 | 41.3 s |
| Agent, Gemini, two runs | 25, 22 | 9, 5 | 2, 3 | 2, 2 | 6, 6 | 6, 6 | 4, 4 | 5–5.5 | 9, 12 | 21–25 s |

- **Agent, Gemma against RAG, Gemma:** -2.5 points [-15.8, +9.8]: no gain, for about 14 times the time.
- **Against the agent with Gemini:** -17.5 [-28.2, -7.5] and -10.0 [-22.5, +2.5] for its two runs.
- **It doesn't stop.** A right moment was shown by step 2 in 22 of the 24 time questions, yet 36 of 40 ran to the limit.
- **2 invalid answers**, both saying "no" or "not found" in words, which was right: at best 20. One cited captions that don't
  exist. The other answered before the last step, where the format is not enforced.

### A prompt with a stopping rule (`agent_v5`): not adopted

`agent_v2` with one line replaced by three checks to make after every tool result. An early answer is now also written in the
enforced format (it wasn't before), so two things changed. Bar set before the run: clearly beat Gemma's RAG (19).

| On the 40 | Right | find (16) | next (8) | order (4) | yes/no (6) | never (6) | Invalid | Hit the step limit | Time, median |
|---|---|---|---|---|---|---|---|---|---|
| Agent, Gemma, `agent_v2` | 18 | 7 | 1 | 1 | 4 | 5 | 2 | 36 | 41.3 s |
| Agent, Gemma, `agent_v5` | 19 | 6 | 2 | 0 | 5 | 6 | 0 | 31 | 40.7 s |

- **No gain:** +0.0 points against its RAG [-12.8, +11.6], +2.5 against `agent_v2` [-7.9, +13.5].
- **It still doesn't stop:** 31 of 40 reached the limit, and 14 exact repeats of an earlier call although the prompt forbids them.
- **Conclusion at 40 questions:** not adopted. All dev questions (next section) show more.
- Not tried: `zoom_in`, thinking on, Qwen as the agent's planner.

### The same version on all 617 dev questions

Run because 40 questions show only big differences. Captions only, `agent_v5` (`--prompt-version 5`), enforced format, reranker
on, $0, about 53 minutes.

| | Right, check (357) | Right, tuning (260) | Right, all (617) | find (294) | next (114) | order (51) | yes/no (80) | never (78) | Wrongly refused |
|---|---|---|---|---|---|---|---|---|---|
| RAG, Gemma | 110 | 79 | 189 | 43 | 8 | 13 | 51 | 74 | 49% |
| **Agent, Gemma** | **111** | **99** | **210** | 66 | 24 | 15 | 41 | 64 | 27% |
| RAG, Gemini | 126 | 95 | 221 | 53 | 8 | 25 | 60 | 75 | 43% |

- **Against Gemma's RAG:** +3.4 points [-0.9, +7.3], not clear in total. Clear by type: find +7.8 [+3.5, +12.1], next +14.0
  [+2.9, +24.6], never -12.8 [-19.8, -6.7]. The gain is on the tuning videos (+7.7) and not on the check videos (+0.3).
- **Against the agent with Gemini, same tools (check, 111 and 140):** -8.1 [-12.2, -5.1]. On times they are level (find 30 and 31 of
  165, next 12 and 12 of 63). Gemma loses on yes/no, order and never.
- **"Not found" to a yes/no question:** 33 questions whose answer is "no" got "not_found", which counts as wrong; Gemini's
  agent did this 0 times on check. The prompt asks for "no" there. Counted as "no", afterwards and without a new run,
  the agent would have 243 against 206 for Gemma's RAG counted the same way (+6.0 [+2.4, +9.4]), and 133 against 140 for
  Gemini's agent on check (-2.0 [-6.1, +2.4]). An estimate, not a result: we saw the answers first.
- 495 of 617 ran to the step limit; 5 invalid answers.

### Yes/no questions can only be answered yes or no (`strict_yes_no`, on for `gemma4`)

RAG with Gemma makes the same mistake (34 of 131 yes/no-type questions got "not_found", the agent 52; Gemini and Sonnet 0), so
the rule applies to both. A question counts as yes/no by its first word ("did", "was", "anything" ...), never by the answer
key; that sorts all 617 dev questions correctly, but the word list was written after seeing them. Rerun on the 260 tuning
questions, RAG with the same captions as before:

| On the 260 | Right | Yes/no-type right (53) | ... truth "no" (23) | ... truth "yes" (30) | All others right (207) |
|---|---|---|---|---|---|
| RAG, Gemma, before | 79 | 28 | 15 | 13 | 51 |
| RAG, Gemma, with the rule | 85 | 33 | 20 | 13 | 52 |
| Agent, Gemma, before | 99 | 27 | 8 | 19 | 72 |
| **Agent, Gemma, with the rule** | **102** | 36 | 20 | 16 | 66 |

- **Agent against RAG, both with the rule:** +6.5 points [+0.8, +12.7], clear.
- **The rule in the agent:** yes/no-type +17.0 [+1.9, +31.5], clear; in total +1.2 [-4.7, +8.8], not clear, because the other
  questions went from 72 to 66. The rule doesn't touch those, so that is Gemma's own variation between runs: 16 of the 207
  changed between right and wrong.
- For scale, on the same 260: RAG with Gemini 95, RAG with Sonnet 106, the main system (E: Gemini with `zoom_in`) 122.
- **E against Gemma's agent with the rule:** +7.7 points [0.0, +16.2], just at the edge of clear. E can look at frames and
  Gemma's agent only reads captions, so this is not a comparison of the planners alone.
- Only on tuning videos, where we found the problem. The check questions can't confirm it: we saw the same pattern there.

## gpt-oss-20b with llama.cpp: first check (2026-12-30)

Its weights are already 4-bit, and smaller versions save almost nothing (11.5 GB against 12.1), so we changed the program
instead: llama.cpp b13816, `serving/serve.sh gpt-oss-agent`, planner `gpt_oss`. It uses 12.1 GB, 14.6 GB with `reranker-small`.
Thinking low, `agent_v2` (chosen before the run), captions only, yes/no rule on.

| Same 10 questions | Right |
|---|---|
| Agent, gpt-oss-20b | 3 |
| Agent, Gemma (`agent_v2` / `agent_v5` / `agent_v5` with the rule) | 4 / 5 / 5 |
| RAG, Gemma with the rule / Gemini | 4 / 5 |
| Agent, Gemini, two runs | 8, 6 |

- **It works:** 40 tool calls without an error, no invalid answer, median 17.5 s.
- **It stops by itself:** 2 of 10 hit the step limit.
- **None of the 6 time questions was right.** In 3 it had the right area but the wrong times. It searches again rather than reading
  the timeline (36 searches, 4 timelines).
- 10 questions show that it works, not how good it is.

### All 617 dev questions: not adopted

Same settings, 34 minutes for both systems, $0. RAG got Gemini's saved captions. Bar set before the runs: its agent clearly
beats Gemma's agent on the 260 tuning questions (102), or we stop testing local models.

| Right | Tuning (260) | Check (357) | All (617) | find (294) | next (114) | order (51) | was_there, anything (80) | never (78) |
|---|---|---|---|---|---|---|---|---|
| **Agent, gpt-oss-20b** | **93** | **117** | **210** | 50 | 12 | 29 | 56 | 63 |
| RAG, gpt-oss-20b | 78 | 123 | 201 | 44 | 6 | 24 | 54 | 73 |
| Agent, Gemma, with the rule | 102 | not run | | | | | | |
| Agent, Gemma, without the rule | 99 | 111 | 210 | 66 | 24 | 15 | 41 | 64 |

- **Bar not met:** -3.5 points against Gemma's agent with the rule [-8.3, +2.0]. Not clearly worse, but not better.
- **The equal totals on all 617 flatter gpt-oss:** it had the yes/no rule everywhere, Gemma's agent didn't. On find and next, which the
  rule doesn't touch, it has 62 against Gemma's 90 of 408.
- **Its agent hardly beats its own RAG:** +1.5 [-1.9, +4.8] in total; +5.8 [+2.4, +9.6] on tuning, -1.7 [-6.1, +2.7] on check.
- Against the main system (269 of 617): -9.6 [-13.5, -5.7].
- **Better than Gemma at running:** median 21 s against 42 s, 141 of 617 at the step limit, 7 invalid answers.
- Not tried: more thinking (medium, high), a prompt of its own.

**Gemma 4 12B stays the free planner, and we stop testing local models.**

## Cheaper hosted planners: Haiku 5.5 (2026-12-31): not adopted

Main system E with only the planner changed (`haiku`, through Claude Code, medium effort, Sonnet's settings), once on the 260
tuning questions. Bar set before the run: at most about 5 questions below Gemini's 122.

| E on tuning, planner | Right | find (129) | next (51) | order (24) | was_there, anything (29) | never (27) | Zoom cost | Median time |
|---|---|---|---|---|---|---|---|---|
| Gemini 3.8 Flash | **122** | 48 | 8 | 16 | 23 | 27 | $1.46 | 52 s |
| Sonnet 5.5 (258 answered) | 118 | 46 | 11 | 15 | 24 | 22 | $0.46 | 13 s |
| **Haiku 5.5** | **107** | 32 | 9 | 16 | 24 | 26 | $0.12 | 12 s |

- **Bar not met:** -5.8 points against Gemini [-11.7, -0.8]; -4.7 against Sonnet [-10.3, 0.0].
- **The whole loss is in "find"** (32 against 48). Its times are often near but not close enough: over find and next, 64 answers
  overlapped the event with IoU under 0.5 (Gemini 53) and 48 were in the wrong place (Gemini 27).
- It hardly looks: 50 zooms in 260 questions. Whether that causes the loss isn't tested.
- No failed or invalid answers. 22,964 tokens in, 1,227 out per question, including what Claude Code adds: about $0.003 for the
  planner at API prices (computed, not billed), against $0.035 for Gemini from January.
- Not tried: high effort, a prompt of its own.

## Cheaper hosted planners: Gemini 3.5 Flash-Lite (2026-12-31): not adopted

Same test as Haiku's: main system E, only the planner changed (`flash_lite`), once on the 260 tuning questions, same bar.
Thinking level "minimal": the model rejects `thinking_budget: 0`. No thinking tokens were used. zoom_in stays on Gemini 3.8 Flash.

| E on tuning, planner | Right | find (129) | next (51) | order (24) | was_there, anything (29) | never (27) | Planner cost | Zoom cost | Median time |
|---|---|---|---|---|---|---|---|---|---|
| Gemini 3.8 Flash | **122** | 48 | 8 | 16 | 23 | 27 | $4.62 | $1.45 | 52 s |
| **Gemini 3.5 Flash-Lite** | **108** | 38 | 8 | 14 | 23 | 25 | $2.03 | $1.19 | 13 s |

- **Bar not met:** -5.4 points against Gemini [-9.8, -2.4]. No difference from Haiku: +0.4 [-4.3, +5.8].
- Most of the loss is in "find" again. Over find and next, 49 answers were in the wrong place (Gemini 27).
- It zooms about as much as Gemini, and still finds less. So few zooms can't be the whole explanation for the cheap planners' loss.
- 163 of 260 questions ended at the step limit (Gemini 110). No failed or invalid answers.
- From January, at the same use: about $0.017 per question with zooms, against $0.047 for Gemini as planner.

**Gemini 3.8 Flash stays the main planner.** GPT-6 Luna (needs an OpenAI key) and DeepSeek were not run.

## gpt-oss-20b again: more thinking, and the format described (2026-12-31): not adopted

Agent, captions only, yes/no rule, the 260 tuning questions, $0. One change at a time. Bar: clearly beat Gemma's 102.

| gpt-oss-20b | Right | find/next (180) | One-word reasons | Hit the step limit | Tokens out |
|---|---|---|---|---|---|
| Low thinking (2026-12-30) | 93 | 32 | 91 | 56 | 629 |
| Medium thinking (259 answered) | 91 | 35 | 99 | 149 | 1,710 |
| Low, format described | 87 | 28 | 0 | 64 | 627 |
| Medium, format described (259 answered) | 88 | 27 | 0 | 149 | 1,848 |
| Gemma with the rule, for comparison | 102 | 42 | 4 | 199 | 431 |

- **We enforced the answer format without telling the model about it** (`json_schema` in llama.cpp only limits what it can write).
  A third of its answers had "time" or "not_found" as the reason, and 10 to 12 time questions got a yes or no. `describe_format`
  adds the format to the system message of the final request. The answers became readable; the score did not rise: -2.3 points at low thinking
  [-6.3, +0.7].
- **Medium thinking doesn't help either:** -0.4 [-4.3, +3.2] without the description, +0.4 [-4.1, +4.3] with it.
- Best guess at the weakness: choosing the moment, not finding it. At low thinking with the description, its results contained
  the right moment for 165 of 180 time questions, and for 97 a single caption's window would have been correct. It got 28 right.
- Medium with the description against Gemma with the rule: -5.0 [-10.0, -0.4].
- One question failed in each medium run: llama.cpp's chat template rejected a message (error 500).
- These runs sent 2 questions at a time (the server's slots) instead of 8, so their times can't be compared with the first run's.
- Not tried: high thinking, a prompt of its own.

## Runs

gpt-oss-20b, second round: under `runs/answers/agent-captions/gpt_oss/gemini-3.8-flash/dev/` `20261231-120700_fe6fee2` (medium),
`20261231-123512_fe6fee2` (8 questions, trial), `20261231-123537_fe6fee2` (low, described), `20261231-124656_fe6fee2` (medium,
described).

Flash-Lite: under `runs/answers/agent-all/flash_lite/gemini-3.8-flash/dev/` `20261231-113615_639ea50` (failed: thinking budget 0),
`20261231-113642_639ea50` (4 questions, trial), `20261231-113721_639ea50`, `20261231-113726_639ea50`, `20261231-114011_639ea50`
(130 + 90 + 40 = the 260).

Haiku: under `runs/answers/agent-all/haiku/gemini-3.8-flash/dev/` `20261231-110857_639ea50` (4 questions, trial),
`20261231-110930_639ea50`, `20261231-110935_639ea50`, `20261231-111514_639ea50` (130 + 90 + 40 = the 260).

gpt-oss-20b: under `runs/answers/agent-captions/gpt_oss/gemini-3.8-flash/dev/` `20261230-205122_639ea50` (10 questions),
`20261230-210125_639ea50` (tuning), `20261230-211600_639ea50` (check); under `runs/answers/rag/gpt_oss/gemini-3.8-flash/dev/`
`20261230-211309_639ea50` (tuning), `20261230-213118_639ea50` (check).


As the agent's planner, under `runs/answers/agent-captions/gemma4/gemini-3.8-flash/dev/`: `20261230-150742_639ea50` (first),
`20261230-151041_639ea50` (format enforced), `20261230-151644_639ea50` (all 40, with the reranker),
`20261230-154714_639ea50` (all 40, `agent_v5`), `20261230-160025_639ea50` (check, `agent_v5`),
`20261230-162941_639ea50` (tuning, `agent_v5`), `20261230-172218_639ea50` (tuning, `agent_v5`, yes/no rule).
RAG with the yes/no rule: `runs/answers/rag/gemma4/gemini-3.8-flash/dev/20261230-171941_639ea50`.


Under `runs/answers/rag/<planner>/gemini-3.8-flash/dev/`, tuning then check:

- `gemini`: `20261226-205515_b97a33a`, `20261227-022237_b97a33a`
- `sonnet`: `20261227-020807_b97a33a`, `20261227-022234_b97a33a`
- `gemma4`: `20261227-043310_b97a33a`, `20261227-043503_b97a33a`
- `qwen` (Qwen3-VL-8B): `20261227-013319_b97a33a`, `20261227-045116_b97a33a`
- `qwen35`: `20261227-042800_b97a33a`, `20261227-043009_b97a33a`
