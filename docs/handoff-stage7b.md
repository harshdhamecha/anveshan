# Stage 7b handoff (2026-12-30)

For the next session. Read this first, then `docs/prompts/stage7b-agent-prompt.md` (the build prompt; its plan changed, see
"Decisions"). The full log is in Claude's project memory, `stage7b-agent-decisions.md`.

## Where we are

The agent is built, measured and frozen, and the code is committed (`639ea50`). The docs and the Sonnet planner were added on 2026-12-30 and are
**uncommitted**; the user does the commits. The last full check had 599 tests passing and ruff clean. Nothing is running: the reranker is stopped, Postgres is up in Docker.

**Left in Stage 7b:**

1. ~~Part F: Sonnet as the agent's planner~~: done 2026-12-30 on all 40 questions. 22 right, the same as Gemini. Run
   `agent-all/sonnet/…/20261230-121201_639ea50`; ignore `20261230-120653` (faulty). Details in decision 0017.
2. ~~Docs~~: done 2026-12-30 (list below).
3. ~~Final report~~: given 2026-12-30. The results are in decision 0017.

## Sonnet as planner on all dev questions (done 2026-12-30)

Check: 143 of 357 right, Gemini 147 (no clear difference). Sonnet finds more events and invents far more. Details in decision 0017.
Runs: check `20261230-123738_639ea50`, tuning `20261230-130516_639ea50` (258 of 260).

## Results

357 check questions (20 videos never used for tuning), one run per system, all with Gemini 3.8 Flash as planner:

| System | Right | Cost per question | Run folder (under `runs/answers/`) |
|---|---|---|---|
| A: RAG | 126 | $0.002 | `rag/gemini/gemini-3.8-flash/dev/20261227-022237_b97a33a` |
| B: all captions, one call | 128 | $0.002 | `all_captions/gemini/gemini-3.8-flash/dev/20261228-134756_bb38483` |
| D: agent, captions only | 140 | $0.014 | `agent-captions/gemini/gemini-3.8-flash/dev/20261228-134756_bb38483` |
| **E: D + `zoom_in` (main system)** | **147** | $0.022 | `agent-all/gemini/gemini-3.8-flash/dev/20261229-174324_bb38483` |

| E's lead | Points | 95% interval | Clear? |
|---|---|---|---|
| over A | +5.9 | +1.8 to +10.2 | yes |
| over B | +5.3 | +1.3 to +10.0 | yes |
| over D | +2.0 | −1.9 to +5.6 | no (29 fixed, 22 broken) |

| Type (questions) | A | B | D | E |
|---|---|---|---|---|
| find (165) | 22 | 23 | 31 | 32 |
| next (63) | 5 | 4 | 12 | 13 |
| order (27) | 15 | 15 | 14 | 17 |
| was_there (31) | 21 | 21 | 22 | 22 |
| anything (20) | 15 | 15 | 15 | 15 |
| never (51) | 48 | 50 | 46 | 48 |

- Wrongful "not found": A 46%, B 46%, D 21%, E 17%. E against D is a clear difference.
- E's weak spots: 71 of 165 "find" answers are near-misses (right area, times not close enough), and 139 of 357 questions
  hit the 8-step limit. The limit's effect has not been tested.

**Detail questions** (`eval/questions_detail_dev_v1.json`, 20 yes/no questions about things captions leave out; the user checked
them, 19 agreed, 15 of those before seeing the draft answer): **D 7, E 16 of 20**; on the 19 agreed, D 7, E 15
(+42 points, +24 to +61). The set favours E on purpose: it shows that zooming helps with details, not that E is better overall.
Runs: `20261228-163124_bb38483` under `agent-captions` and `agent-all`.

**The 40 development questions** (`eval/agent_dev40_v1.json`): A 18, B 19, D 25 then 22 (repeat), E 22. Repeating the same system
moved the total by 3, so differences of that size on the 40 mean nothing.

**Spend:** about $20 on Gemini for Stage 7b.

## Decisions (don't reopen)

- **Final E = `agent_v2` + `tools_v4`, with `tools.zoom.look_again: false`.** A look without a region crops to where people are.
  This is what `configs/default.yaml` runs by default (`agent.main_tool_set: all`).
- **No more tuning of E's zoom** (user, 2026-12-29).
- Tried, not used, still in the repo: `agent_v3`; and `agent_v4` + `tools_v5` + the `look_again` notes. The second set got 18 of 20
  details and 21 of 40, but looked at the whole picture in 56 of 67 looks. **Quote 16 of 20 for the final E, not 18.**
- C (`rag_timed`) dropped. `find_boundaries` is built but hidden from the agent and MCP: 16 fixed, 13 broken alone.
- The check questions are used up: totals only, don't read single answers, don't tune on them.
- Test was run on 2026-12-31 (decision 0021). Don't tune on it, and never run the 40 held-out videos in
  `eval/agent_test1000_v1.json`: the user keeps them for their own final testing.

## Part F (done 2026-12-30; this was the plan)

`ClaudeCode` (`src/anveshan/agent/claude_code.py:67`) makes one `claude -p` call with all tools off and one fixed JSON schema. Keep
the tools off: our loop must stay in charge. It needs a `bind_tools` that puts the tool descriptions and history into the text and
asks for JSON that is either one tool call or the final answer, then returns an ordinary `AIMessage` with a tool call. The loop,
limits and prompts don't change. Add the tests the build prompt lists.

To check first:

- **Time:** `agent.timeout_s` is 180 s for a whole question, and each step starts a new `claude` process. Up to 8 steps may not fit.
- **Cost guard:** the harness estimates $0 for a planner that isn't Gemini, but `zoom_in` still calls Gemini. Expect a few cents for
  10 questions.
- One tool call per step, where Gemini may ask for several: say so in the results.
- Take the 10 from the 40 (`--questions-from eval/agent_dev40_v1.json --limit 10`). Report time and plan usage per question. A bigger
  run needs a new OK.

## Docs (done 2026-12-30)

- `docs/decisions/0017-agent-design.md` (new; the number is reserved): the answer format and scoring from 7a, the ladder and its
  results, the loop and limits, `find_boundaries`, what was tried and dropped, known limits.
- The primers `docs/concepts/{how-an-agent-loop-works,finding-exact-times,agents-in-production}.md`: add real results, and a real
  trace beside the hand-written example.
- `docs/design.md` (Phase 3 and the tool table), and mark 7b in `docs/plan-dec16-31.md`.
- A table of measured costs instead of the estimates in §6 of the build prompt.

## Watch out

- **Gemini's price doubles after 2026-12-31** ($0.75 / $3.75 to $1.50 / $7.50 per million tokens). Done on 2026-12-31:
  the config holds the new prices.
- A running Anveshan MCP server needs a restart to pick up the current tools.
- **Never run the database tests in two processes at once:** they share the `anveshan_test` database and delete each other's rows.
- LangSmith: only D and E on the 40 are sent until January; use `--no-langsmith` for everything else. Never pay for it.
- Known fault, not fixed: the vision model that wrote the captions also does the zooms, so a zoom can repeat a caption's mistake
  (the scooter question).
- Not run: D or E on the other 220 tuning questions (about $3 and $5 at today's price).

## Commands

```bash
# reranker, needed by A, D and E (port 8002); stop it afterwards
bash serving/serve.sh reranker
pkill -f "vllm serve Qwen/Qwen3-Reranker-0.6B"

# run the main system on a question file; continue a stopped run
uv run python -m anveshan.eval.harness --system agent --vision gemini --questions-from <file> --no-langsmith
uv run python -m anveshan.eval.harness --resume <run folder> --no-langsmith

# compare two runs; read one trace
uv run python -m anveshan.eval.compare_runs <run A> <run B>
uv run python -m anveshan.eval.show_trace --help

# all tests in about 10 s: the database files in one process, the rest beside it
DB=$(grep -lE "\bconn\b|anveshan_test|rag_fixture" tests/test_*.py)
uv run pytest -q $DB & uv run pytest -q $(ls tests/test_*.py | grep -vxF "$DB") & uv run ruff check & wait
```

## Working with the user

- Ask before every paid run, with the estimate. End with one plain question naming the action.
- Learning is the main goal: plain language, one experiment at a time, a raw example at stop points.
- Prompts and `eval/*_v<N>.json` are never edited in place. No new dependencies, no vllm or torch code in this environment.
