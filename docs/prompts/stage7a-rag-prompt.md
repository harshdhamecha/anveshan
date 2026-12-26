# Stage 7a — RAG baseline and scoring

## 0. How to work (read first)

- **Stop points.** Work in the order of §7, which has three stop points (**STOP 1–3**). At each one, stop and
  wait for my go-ahead. Report:
  - what was built, with file paths;
  - one raw example of what that part reads or produces;
  - the test results;
  - the small details you decided yourself, and anything that differed from this prompt;
  - 2–3 questions to check my understanding (don't answer them; I'll try first).
- **Read before writing:** `docs/concepts/rag-baseline-and-scoring.md` (the decisions this prompt builds),
  `docs/concepts/building-an-eval-set.md`, `docs/decisions/0016-agent-tools.md`, `tools/search.py`,
  `tools/context.py`, `tools/render.py`, `tools/errors.py`, `index/rerank.py`, `caption/clients.py`,
  `eval/questions.py` (`to_items`), `eval/caption_stats.py`, `ingest/runlog.py`, `config.py`.
- **Read the installed LangChain, not tutorials.** Many examples online are for 0.x. Check names and arguments in
  `.venv/lib/python3.12/site-packages/` and the current docs.
- **Don't assume.** If a file, field or setting isn't where this prompt says, check, adapt and report it.
- I do the commits.

## 1. Goal

Answer every dev question with plain RAG (one search, one LLM call), score the answers, and save everything
needed to compare with the agent in Stage 7b.

**Not in this stage:** the agent loop, the Qwen planner, zoom, the test split, confidence intervals.

## 2. Settled decisions (don't reopen)

| Topic | Decision |
|---|---|
| Main time score | Recall@1 at IoU 0.5, with 0.3, 0.7 and mean IoU beside it |
| How times are given | free start and end times, plus the handles of the captions used |
| Several correct moments | the best-matching one counts |
| "Not found" on a yes/no question | wrong, and also counted as a wrongful refusal |
| RAG and zoom | RAG can't zoom |
| Search | `tools.search.search_hits`: the question's video only, gated windows, top 5, **reranker on** |
| Search query | the question exactly as written, spelling mistakes included; no rewriting step |
| Framework | LangChain for models and structured output; its agent API (on the LangGraph runtime) follows in 7b |
| Planner model | Gemini (`models.planner.gemini`) |
| Caption sets | both: Gemini and Qwen x2-v2 |
| Split | dev only |
| Traces | full copy of every question on disk, and on LangSmith as far as the free plan goes. Never pay (2026-12-26) |

## 3. What exists

- `eval/questions_dev_v6.json`: 617 questions about 32 videos. Fields used here: `id`, `event_id`, `video`,
  `level`, `type`, `wording`, `question`, `answer`, and on hard wordings `clean_question` and `has_typo`. Level 0
  has no `event_id` or `wording`. `answer.kind` is `time` (with `spans`), `yes_no` (with `value`) or `not_found`.
- `open_context(...)` gives a connection, embedder, reranker and `E…` handles for one video.
- The reranker is a local server on port 8002 (`serving/serve.sh reranker`).

## 4. Work

### Part A — Scoring (`src/anveshan/eval/metrics.py`)

Pure functions with no database or model:

1. `iou(a, b)` and `best_iou(answer, spans)`.
2. `score(question, answer)` → one row: correct or not, IoU, refusal, answer kind.
   - Time question: correct at a threshold when `best_iou` reaches it. Any other answer kind scores IoU 0.
   - Yes/no question: the value must match. `not_found` is wrong and a refusal. A time answer is wrong.
   - "Never happens" question: only `not_found` is correct.
3. `summarise(rows)` → scores by level, type and wording:
   - find / next: Recall@1 at 0.3, 0.5 and 0.7, and mean IoU;
   - yes/no types: accuracy on "yes", accuracy on "no", and their average;
   - never: correct not-found rate;
   - levels 1–2: wrongful refusal rate;
   - always the number of questions **and** the number of events.

### Part B — RAG (`src/anveshan/agent/`)

1. `answer.py`: one Pydantic answer model, shared with the agent later: `kind` (`time` | `yes_no` | `not_found`),
   `start_s`, `end_s`, `value`, `evidence` (handles), `reason` (short). Validate that the fields fit the kind,
   that `0 ≤ start < end ≤ video length`, and that every handle was shown to the model.
2. `models.py`: make a LangChain chat model from `models.planner.<name>`. Only Gemini is run now, but keep the
   provider choice in this one place, since 7c adds Qwen through vLLM's OpenAI-compatible API.
3. `rag.py`: `search_hits` → the captions as text → one structured-output call → the answer.
   - Render captions with `render.event_line`, so RAG and the agent read the same lines.
   - Tell the model the video length. **Don't** tell it the level, type, wording or category.
   - Keep the raw message, for token counts and for parsing failures.
   - An invalid answer gets one retry that includes the validation error. A second failure is scored as wrong and
     counted separately as `invalid_answer`.
4. `docs/prompts/rag_v1.md`: the prompt, versioned like the others. It must say:
   - captions are automatic and can be vague or wrong;
   - times are seconds from the start of the video;
   - early / middle / late means the first, second or last third of the window;
   - give the time of the event itself: it may be shorter than a window or cover several;
   - for "what happens after X", answer with the time of what comes next, not of X;
   - questions may contain spelling mistakes;
   - use `not_found` when the captions don't support an answer.

   Don't put dev questions or captions in the prompt as examples.

### Part C — Harness (`src/anveshan/eval/harness.py`)

1. `uv run python -m anveshan.eval.harness --system rag --vision gemini|qwen [--limit N | --videos …] [--yes]`.
   Take the system as a function (question + context → answer + trace), so 7b can plug in the agent.
2. **Refuse the test split.** Stage 8 adds that on purpose.
3. Before the first question, check that Postgres, the reranker and the planner answer. If the reranker is down,
   stop with the command that starts it. **Never fall back to search without it.**
4. Run questions concurrently (limit in config). Check how the database connection and the context behave under
   concurrency; use one context per question and share only what is safe to share.
5. **Infrastructure failures** (server down, rate limit after retries) are not wrong answers. List them, and let
   `--resume <run>` run only those. A score table with missing questions says so at the top.
6. **Outputs** in a `runlog.start_run` folder: `manifest.json` (config, git, question file, prompt version, model
   version, LangSmith project), `answers.jsonl`, `traces.jsonl` (every question, in full), `scores.parquet`,
   `summary.md`.
   `answers.jsonl` keeps only what scoring, Part D and `--resume` need: question id, answer, the hits' event keys,
   handles and times, tokens, cost, latency, and the LangSmith run id.
7. A trace (one per question, on disk and on LangSmith) holds: the question, the hits (event key, handle, times, similarity, rerank score), the exact text sent,
   the raw reply, the parsed answer, retries, tokens, cost and latency per step.
8. **Cost guard:** estimate first, and refuse above the configured limit without `--yes`.
9. **LangSmith tracing** is on for harness runs and off in tests.
   - `LANGSMITH_API_KEY` comes from `.env` (typed in `config.py`, added to `.env.example`); the project name comes from
     config. Missing key: stop before the first question.
   - Tag each trace with the run folder, system, planner, caption set, question id, type and wording, so 7b's agent
     traces can be compared with these. Tags are never sent to the model.
   - Send text only: question, captions, prompt, reply. No video, frames or keys.
   - Send everything that is still queued before the program exits, and report how many traces arrived.
   - Tracing trouble must not change an answer or a score.
   - Free plan: 5,000 traces a month, kept 14 days. Count what earlier runs sent this month and stop sending at the
     limit; the rest is on disk only. Print how many a run will send.
   - `--no-langsmith` runs with the disk copy only.

### Part D — Checks in the summary

For find and next questions:

- **Right moment in the top 5?** A hit counts when its window overlaps a true span by at least min(1 s, the span's
  length). Split wrong answers into "not in the top 5" and "in the top 5, but answered wrongly".
- **The model's times against whole windows:** also score the span from the earliest start to the latest end of the
  captions it cited. If that beats its own times, say so clearly.
- **Spelling:** scores for hard questions with and without a mistake. These are different questions, so call it a
  hint, not a measurement.

### Part E — Tests

No live models; database tests skip when Postgres is down, like `tests/test_tools_db.py`.

- IoU: the primer's three examples (0.88, 0.14, 0.22), no overlap, touching ends, several spans.
- Every pairing of question kind and answer kind.
- Always-"yes" and always-"not found" systems get the scores the primer says they should.
- Answer validation: times outside the video, end before start, an unknown handle, fields that don't fit the kind.
- RAG with a fake chat model: a good answer, one retry that works, two failures.
- The text sent to the model contains no level, type, wording, category or correct answer.
- The harness refuses the test split, stops when the reranker is down, keeps infrastructure failures apart from
  wrong answers, and resumes only what is missing.

## 5. Config

Every value goes in `configs/default.yaml`, typed in `config.py`: RAG prompt version and output cap; harness question
file per split, IoU thresholds, concurrency and cost limit ($2). Reuse what exists (`tools.search.k`, the reranker,
the Gemini prices) instead of copying it. Don't add settings nothing needs.

Add with `uv add`: `langchain`, `langchain-google-genai`, `langchain-openai`. No existing package may be downgraded;
if one would be, stop and show me.

## 6. Cost and time

- Rough estimate: 1,200 tokens in and 250 out per question ≈ $0.002, so ≈ $1.20 per caption set and ≈ $2.40 for
  both. Replace it with the measured cost at STOP 2.
- Ask me before the full runs.

## 7. Order of work

1. Part A with its tests.
   **STOP 1: the scorer.** Give me five made-up answers to score by hand, without the results, then compare.
2. Dependencies, config, Part B, and the parts of C needed to run a few questions. Run about 20 dev questions covering
   every type and wording, on Gemini captions.
   **STOP 2: real answers.** Show 10 full traces, right and wrong ones, and the measured cost per question. We may
   change the prompt here (a new version file), judging by the kind of mistake, not by single questions.
3. The rest of C and D, with tests. After my OK, run all of dev on both caption sets.
   **STOP 3: the score table.** Show both caption sets by type and wording, the Part D checks, and three findings in
   plain words, each with an example.
4. Docs:
   - `docs/decisions/0017-agent-design.md`: start it with the answer format, RAG design, scoring and framework;
     Stage 7b completes it.
   - `docs/concepts/rag-baseline-and-scoring.md`: add the real results.
   - `docs/plan-dec16-31.md`: mark 7a done.
5. `uv run pytest` and `uv run ruff check` pass. Final report: results, cost, what you decided yourself, and the files
   changed.

If time runs short, cut the spelling check first, then `--resume`. Never cut the infrastructure/wrong-answer split, the
traces, or the "right moment in the top 5" check.
