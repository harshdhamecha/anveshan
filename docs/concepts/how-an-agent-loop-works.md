# How an agent loop works

Stage 7b builds the agent. This primer explains what an agent is, using one of our own questions, and lists what
can go wrong with it.

- Status: written 2026-12-27, before any code. Real results added 2026-12-30: "A real trace", "What it really cost" and
  "What happened". The design and all numbers are in decision 0017.
- Next primers: `finding-exact-times.md` and `agents-in-production.md`.
- Before this: `rag-baseline-and-scoring.md` (the system the agent has to beat), `tool-design-for-llms.md`.
- Tool outputs below are real (dev, Gemini captions, reranker off). **The agent's replies in the first example
  are written by hand**, because the agent didn't exist yet. "A real trace" shows the real thing.

## The words you need

| Word | Meaning |
|---|---|
| Agent | an LLM in a loop that picks tools, reads the results, and decides when it can answer |
| Planner | the LLM inside the agent (Gemini while we develop) |
| Tool | a function of ours that the planner may ask for, such as `search_events` |
| Tool call | the planner's request: a tool name and its arguments |
| Tool result | the text our code sends back |
| Step | one call to the planner. It ends in a tool call or in the answer |
| Context | everything sent to the planner in one step |
| Middleware | our own code that LangChain runs before or after a step |

## The one idea

In RAG, **we** wrote the steps: search once, answer once. In an agent, **the LLM chooses the next step** after
seeing the last result.

```
RAG:    question → search → answer
Agent:  question → LLM → tool → LLM → tool → … → LLM → answer
```

The planner never runs anything. It only writes "please run `get_timeline` from 132 to 158". Our code decides
whether to run it, runs it, and sends back the text.

## A real question

`Robbery088_x264`: **"What happens once the robber jumps out the window?"**
Correct answer: 145.5–151.4 s (the man goes back in and closes the door).

**RAG answered "not found".** Two things went wrong:
- The captions say the robber climbs over a metal **gate**. None says "window", so it refused.
- The answer comes *after* the thing the question describes. Neither caption of 144–152 s was in the top 10.

An agent could do this:

**Step 1.** The planner asks for a search in its own words.

```
search_events(query="a man climbs or jumps out of a window")

E1  132.0–140.0 s (late)   an individual in dark clothing climbs up and kicks backward while trying to escape, …
E2  138.0–146.0 s (early)  A person in a dark jacket and grey pants climbs up and squeezes through the gap
                           above the metal gate, …
(3 more)
```

**Step 2.** E1 and E2 look like the escape, so it asks what comes next.

```
get_timeline(from_s=132, to_s=158)

(7 earlier or overlapping events, E1 and E2 among them)
E11 138.0–146.0 s (early)  A person in a blue jacket and grey pants holds a bat while watching …
E12 144.0–152.0 s (early)  a man in a dark blue sweater and light trousers touches his head and examines his
                           bloody hand near crates, …
E13 144.0–152.0 s (late)   a man in a dark blue sweater and light trousers walks past the freezer towards the
                           store shelves and exits the frame, …
E5  150.0–157.6 s (early)  A person wearing a blue jacket walks away from the counter and exits the frame …
```

**Step 3.** It answers.

```
{"kind": "time", "start_s": 144, "end_s": 152, "evidence": ["E2", "E12", "E13"], "reason": "…"}
```

IoU with the correct answer is 5.9 / 8 = **0.74**, so it counts as correct. The gain came from using the first
result to choose the second call, which a fixed script can't do.

## A real trace

The same video, a neighbouring question: **"what happens afyer guy hits robber with rod"** (typo included).
Correct answer: 140.5–145.5 s (the robber climbs out). RAG got this one wrong. This is what E, the final agent, did:

| Step | The planner asked | What came back (shortened) |
|---|---|---|
| 1 | `search_events("hits robber with rod")` | 5 captions, the best at 90–98 s, 108–116 s and 114–122 s. Last in the list: 132–140 s, "repeatedly strikes … with a bat" |
| 2 | `get_timeline(125, 157.6)` | 12 captions. E12, 138–146 s (early): "climbs up and squeezes through the gap above the metal gate" |
| 3 | `zoom_in(135, 147, "What does the robber … do after being hit?")` | `Z1: unclear`. Evidence: he is hit with a bat, then climbs over the barrier and flees |
| 4 | `FinalAnswer(138, 146, evidence E11, E12, Z1)` | |

IoU 5 / 8 = **0.62**, so it counts as correct. It took 4 steps, 29 s and $0.0136.

What to notice:
- **Step 2 is the agent's advantage.** It picked the *last* fight in the list and read on from there. One search for the
  question's words finds the hits, not what follows them.
- **Step 3 wasn't needed, and was asked badly.** `zoom_in` answers yes, no or unclear. An open question gets "unclear",
  even when the evidence text is useful. We saw this often.
- **The time is the caption's window**, 138–146 s, not a measured one. Here that was close enough. Often it isn't.

Read it in full, for free:

```bash
uv run python -m anveshan.eval.show_trace \
  runs/answers/agent-all/gemini/gemini-3.8-flash/dev/20261228-131023_bb38483 next-0d44d9dc78-hard
```

## What is actually sent

A chat model takes a list of messages and returns one. There are four kinds:

| Message | Written by | In the example |
|---|---|---|
| system | us | the rules |
| human | the user | the question |
| AI | the planner | a tool call, or the answer |
| tool | our code | the text of E1, E2, … |

The tool list (names, descriptions, arguments) is sent beside the messages at every step. After step 1, the list is:

```
system   You investigate one CCTV video …
human    What happens once the robber jumps out the window?
AI       tool call, id "a1": search_events {"query": "a man climbs or jumps out of a window"}
tool     for id "a1": E1 132.0–140.0 s …
```

The id links each result to its request, because a planner may ask for several tools in one step.

**The planner remembers nothing between steps.** Its only memory is this list, so we send all of it again each time.

## The loop in code

We use LangChain's `create_agent`, not this. But this is what it does inside:

```python
messages = [system, question]
for step in range(max_steps):
    reply = planner(messages, tools)
    messages.append(reply)
    if not reply.tool_calls:
        return check_answer(reply)
    for call in reply.tool_calls:
        text = run_tool(call.name, call.args)      # our registry.call_tool
        messages.append(tool_message(call.id, text))
return forced_answer(messages)                     # the limit was hit
```

If you can explain each line, you understand agents. The rest of this page is about making it dependable.

## What it costs

Every step re-sends the history, so the cost grows faster than the number of steps. The first step is about 2,800
tokens: 1,300 for the four tool descriptions and an assumed 1,500 for our rules.

| Step | Sent, in our example | Sent, near the worst case |
|---|---|---|
| 1 | 2,800 | 2,800 |
| 2 | 3,100 | 3,800 |
| 3 | 3,700 | 4,800 |
| 8 | – | 9,800 |
| **Total** | **9,600** | **about 50,000** |

Gemini's price doubles after 2026-12-31, from $0.75 / $3.75 per million tokens (in / out) to $1.50 / $7.50:

| Per question | Until Dec 31 | After |
|---|---|---|
| RAG (measured) | $0.0015 | $0.003 |
| Agent, our example (estimate) | $0.01 | $0.02 |

### What it really cost

Measured on the 357 check questions, at the price until Dec 31:

| Per question | RAG | D: captions only | E: with `zoom_in` |
|---|---|---|---|
| Cost | $0.0015 | $0.0137 | $0.0224 |
| Tokens sent | 987 | 17,199 | 21,538 |
| Steps, median | 1 | 6 | 7 |
| Time, median | 2.4 s | 18.6 s | 34.0 s |

So the estimate of $0.01 was too low, because the agent takes more steps than our 3-step example. The planner, not the
zooming, is 77% of E's cost.

Three ways to keep it down: short tool results (already done), fewer wasted steps, and a hard limit.

## When to stop

| Reason | What happens |
|---|---|
| The planner answers | check the answer; one retry if the format is wrong |
| Step limit (now 8) | one last call without tools: "answer from what you have". "Not found" is allowed |
| Token limit | the same |
| The same call again | tell it that it already has this result |
| A server is down | stop. Recorded as a failure, not scored as a wrong answer |

We record which reason ended each question. If many hit the limit, the limit or the prompt is wrong.

The token limit started at 16,000 "across all steps". Four full steps already pass that, so it is now 60,000. In the
final run no question reached it; 139 of 357 reached the step limit.

## When a tool fails

| Error | Example | Who sees it |
|---|---|---|
| The planner's mistake | the end time is before the start time | the planner, as `error: …` with what to do instead |
| Bad output from the vision model | the reply isn't valid JSON | the planner, as `error: …` |
| Our system | the database is down | only us: the run stops for that question |

An agent can recover from the first two by itself, if the message says what to do. `call_tool` already works this
way (Stage 5a).

## What LangChain does, and what we write

Checked in the installed version, 1.7.1.

| Part | Who |
|---|---|
| The loop and the message list | LangChain, `create_agent` |
| Tool calls in each provider's format | LangChain |
| The tools, their descriptions and errors | us, done in Stage 5a |
| The system prompt | us, `docs/prompts/agent_v1.md` |
| Checking the final answer | us, the same checks as RAG |
| Limits, forced answer, repeated calls | us, as middleware |

Two traps:
- **There is no useful limit by default.** `create_agent` allows 9,999 graph steps.
- **LangChain's own call limit doesn't force an answer.** `ModelCallLimitMiddleware` ends the run with the message
  "limit exceeded". That would be scored as an invalid answer, so we write our own.

## How agents fail

| Failure | What it looks like | Usual fix |
|---|---|---|
| Bad search | searches the question word for word, then gives up | prompt: describe what would be visible, try other words |
| Misread result | the right caption is there, and it picks another | clearer tool output, or a better planner |
| Wrong times | right moment, wrong start or end | still open: `find_boundaries` didn't help enough |
| Stops too early | "not found" after one search | prompt: what to try before refusing |
| Goes in circles | the same search again and again | the repeated-call check |
| Talks itself into it | keeps looking until something seems to fit | ask for evidence; watch the "never" questions |

The last one is the agent's own risk. More looking means more chances to find something that seems to match, so the
"never happens" score can **drop** even when everything else improves.

## What happened

357 questions from videos never used for tuning:

| System | Right |
|---|---|
| A: RAG | 126 |
| B: every caption, one call | 128 |
| D: agent, captions only | 140 |
| E: agent with `zoom_in` | 147 |

- **E beats both simple systems, and the gap is clear.** Most of it is on "what happens next": 13 right of 63, against 5
  for RAG.
- **It gives up less.** Wrongful "not found" fell from 46% to 17%.
- **The "never" risk was real for D:** 46 right of 51, against 50 for B. E had 48, the same as RAG.
- **Wrong times are the biggest failure.** In 94 of 228 time questions E found the right area and missed on the times.
  Only 9 times did it never see the right moment.
- **The 8-step limit is hit a lot:** 139 of 357 questions. We haven't tested whether a higher one helps.
- **Luck matters.** The same system on the same 40 questions got 25 right, then 22.

## How we'll know it works

The final answers are scored by the same code as RAG. For the agent we also look at the path it took:

- **Did it ever see the right moment?** If not, searching failed. If yes, reading or timing failed.
- **Steps, tokens and cost** per question.
- **Why it stopped.**

**The same question can give a different path each time**, because the planner's replies vary. To know how much,
we planned to repeat 20 questions twice. In the end we repeated all 40 development questions once, with D: 25 right,
then 22. So on 40 questions, a difference of 3 means nothing.

## Is an agent always better?

No. It costs more, is slower, and is harder to debug. If the steps are always the same, a fixed script is the
better design. An agent is worth it when the next step depends on what the last one found.

That's why we compare it with two simpler systems: RAG, and one call that reads every caption of the video. The
second one is only a check for our short videos, not a design for real footage.

## Try it yourself: be the agent

Do this before we write the system prompt. It needs Postgres running, and is free as long as you don't use `zoom_in`.

```bash
uv run python -m anveshan.tools try --video <video id> --vision gemini --no-rerank
```

| Video | Question |
|---|---|
| `Vandalism038_x264` | what happens after guy fiddles with bag |
| `Burglary079_x264` | What happens once someone pops the trunk and a few guys in white are hiding inside? |
| `Stealing088_x264` | What happens once the black car's lights flash and go off? |

For each one, write down every call you made, **why** you made it, and what made you stop. Your reasons become the
first version of the system prompt. Don't look up the correct times first.

## Interview questions

Try to answer before reading the answer.

1. **What is the difference between RAG and an agent?**
   In RAG the code fixes the steps. In an agent the LLM chooses each step from the results so far.
2. **Does the LLM run the tools?**
   No. It writes a request. Our code checks it, runs it and sends the result back as a message.
3. **Why do 8 steps cost far more than 8 times one tool result?**
   The LLM has no memory, so each step sends the rules, the tool list and all earlier results again.
4. **The agent hits its step limit. What should happen?**
   One last call without tools that forces an answer, and a record that the limit was hit.
5. **Why hide a database error from the planner?**
   It can't fix it, and it might answer "not found" because of it. That would count our outage as its mistake.
6. **The agent beats RAG on every type except "never happens". Why might that be?**
   It looks more times, so it has more chances to find something that seems to fit.
