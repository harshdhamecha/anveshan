# Anveshan: system design and build plan

Dec 8, 2026 · Harsh

## Context

Anveshan (अन्वेषण, "investigation") is an agent that answers investigation questions over hours of
CCTV footage. It answers with timestamps and evidence clips, and says "not found" when the footage
doesn't support an answer. It is built from scratch, Dec 8–25, 2026.

- **Why it exists:** It's the main portfolio project for a move from computer vision engineering
  (4.5 years) into GenAI / applied AI engineering roles at Indian startups. Most openings are applied
  AI roles (agents, RAG, LLM systems), and this project targets them directly, while drawing on video
  and CV strengths most applicants don't have.
- **What makes it uncommon on a resume:** video instead of text documents, an agent tested against a
  plain-RAG baseline, open models served on your own GPU, and a three-level benchmark built from
  public ground truth.
- **What comes next:** In January, a separate project fine-tunes the vision model (Qwen3-VL-4B,
  provisional name Drishya-4B) on UCA, plugs it into Anveshan, and reruns the same benchmark.
- **Constraints:** One person, about 30 hours a week on this project (the rest goes to DSA and concept
  revision), and a single 16 GB GPU (RTX 5070 Ti) plus paid APIs.

**How to use this doc:** Every phase lists its steps and the design questions it leaves open. The
steps are defaults, not decisions. Challenge them one phase at a time.

## Deliverables and the core idea

### What exists on Dec 25

1. A working app: point it at a folder of footage, it indexes it, you ask questions in a web UI, and
   it answers with timestamps, playable clips and the steps it took.
2. An MCP server exposing the same tools, so Claude Desktop or any other MCP client can query the
   footage.
3. A benchmark and results: three question levels, agent vs plain RAG, a 2×2 grid of API and open
   models, with accuracy, cost and latency.
4. An Indian test set: 27 labelled videos, or ExtrAnom if its authors share it (requested Dec 7).
5. A GitHub repo, a write-up, and a 2-minute demo video.

### Agent vs plain RAG

Plain RAG follows a fixed script: embed the question, fetch the top 5 captions, answer once. The code
decides every step.

In Anveshan, the LLM decides the steps. It picks a tool, reads the result, and decides what to do
next: search again, narrow the time window, look more closely at a clip, or stop. The number of steps
changes per question.

Example: "Did anyone take something from the counter after the shopkeeper left?"

1. `search_events("shopkeeper leaves counter")` returns 14:02:10.
2. `search_events("person at counter", after=14:02:10)` returns 3 candidates.
3. `zoom_in(14:03:40–14:04:10, "does the person pocket an item?")` returns yes, a ring.
4. `cut_clip` exports the clip, and the agent answers with the timestamp and evidence.

Plain RAG would embed the whole question once. Embeddings don't capture "after", and a vague caption
is never checked.

**The hypothesis under test:** the agent roughly matches RAG on single-event lookups, beats it on
multi-step and unanswerable questions, and costs more per query. The benchmark exists to confirm or
refute this. A refuted hypothesis, honestly reported, is still a strong result.

## Architecture

![Anveshan architecture: offline indexing + online agent](images/architecture.png)

*Anveshan architecture · offline indexing + online agent*

Indexing runs once per vision model. At question time, the agent reads the index through search and
goes back to the raw footage through `zoom_in` when a caption is too vague to trust. The plain-RAG
baseline uses the same index but skips the loop.

## Models and data

### Models: two roles, two options each

| Role | API option | Open option (served with vLLM on the local GPU) |
|---|---|---|
| Vision model: captions footage, does zoom-ins | Gemini Flash | Qwen3-VL-8B (4B if memory is tight) |
| Agent model: plans, calls tools | Gemini Flash | Qwen3-8B instruct with tool calling |

That makes a 2×2 grid, and more models aren't worth the indexing time. The open models run one at a
time, since the 16 GB card can't hold both comfortably.

### Data

| Dataset | What it is | Role in Anveshan | Status |
|---|---|---|---|
| [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/) | About 1,900 real CCTV videos, 128 hours, 13 crime types plus normal footage, 320×240 resolution | Source footage | Download started Dec 7 |
| UCA (CVPR 2024) | 23,542 human-written event sentences over UCF-Crime, with start and end times at 0.1 s precision | Ground truth for Levels 1–3 | Check the annotation download on day 1 ([repo](https://github.com/Xuange923/UCA-dataset)) |
| Own Indian set | 27 unlabelled Indian clips: pet fouling, theft, jewellery theft, car damage, property damage, and more | Domain-shift test (US-trained to Indian footage) | To be labelled in Phase 5 |
| ExtrAnom | 1,001 Indian videos, women's-safety anomalies, one description per video, no timestamps, research use only | Optional extra test for descriptions only | Access requested from the authors |

UCF-Crime is low resolution, not high. The Indian domain gap is mostly about setting: two-wheelers,
crowded lanes, Indian shopfronts and clothing, DVR compression and overlays, and black-and-white
infrared footage at night.

## Phase 0: setup and data (Dec 8)

**Goal:** a reproducible repo, working model serving, and a frozen list of evaluation videos.

1. Create the repo, a uv environment, and one config file holding every model name, frame rate,
   threshold and path. Nothing hard-coded.
2. Install vLLM, confirm it serves Qwen3-VL with video input on the 16 GB card, and get a Gemini API
   key with a spending cap.
3. Download the UCA annotations and match them to the UCF-Crime video files.
4. Pick 120 test videos from UCA's test split, spread across all crime types plus normal videos, and
   freeze the list. Indexing all 1,854 videos would take the whole month.
5. Split the 120 into dev (about 35) for tuning prompts and thresholds, and test (about 85) for final
   numbers only.

**Open design questions**

- Is 120 the right number? Too few makes the results noisy; too many makes indexing slow. What does a
  one-video test of indexing time say?
- Spread the videos evenly across crime types, or follow the dataset's own mix? Include normal videos
  at what share?
- Split dev/test by video (safe) or by crime type (a harder test of generalisation)?
- Config format: plain YAML, or Hydra/Pydantic settings? Where do raw videos, caches and indexes live
  on disk?
- How do you version the eval set so every result can be traced back to the exact questions?

## Phase 1: indexing pipeline (Dec 9–11)

**Goal:** turn raw footage into searchable, timestamped, structured events, once per vision model.

1. **Decode:** read each video with PyAV or decord and record fps, duration and camera ID.
2. **Detect and track:** run YOLO + ByteTrack at about 5 fps to get people and vehicles with stable
   track IDs. Store each track's time span.
3. **Choose windows to caption:** caption around tracked activity in about 8-second windows with
   2 seconds of overlap. Also caption a "heartbeat" window every 30 seconds even when nothing is
   tracked, because some events (explosions, fires) have no person in frame.
4. **Caption into structured events:** send each window's frames to the vision model with a strict
   JSON schema:

   ```json
   {"start": 12.4, "end": 18.0, "who": "man in black hoodie", "action": "lifts ring from counter and pockets it", "objects": ["ring"], "where": "jewelry counter", "anomaly": true, "confidence": 0.7, "track_ids": [3]}
   ```

5. **Validate:** parse with Pydantic and retry once on invalid output; log every failure.
6. **Store:** keep videos, tracks, windows and events in Postgres, with each event's text
   (`{who} {action}, {where}`) embedded by bge-large into pgvector, in the same database (decisions
   0011–0013). Search is two-stage: vector search, then a cross-encoder (Qwen3-Reranker-0.6B) rescores
   the top 20 (0015). Repeats across overlapping windows share a `group_id` and are collapsed at query time.
   Captions are cached per window, and embeddings by text hash, so neither is recomputed.
7. **Measure:** indexing time per hour of footage and cost per hour of footage, for each vision model.

**Open design questions**

- Window length and overlap: is 8 s / 2 s right for UCF events, many of which take a few seconds?
  Should windows follow track boundaries instead of a fixed clock?
- Frames per window and resolution sent to the vision model: what's the trade-off between accuracy,
  token cost and GPU memory?
- Caption per time window, or per tracked person? (Per person helps `track_person`; per window catches
  interactions between people.)
- Heartbeat interval: is 30 s enough to catch fires and explosions, and what does it cost on long
  normal videos?
- Which fields does the schema really need? Is confidence from a VLM meaningful, or noise?
- What text gets embedded: the action only, or who + action + where? Which embedding model:
  English-only, or multilingual for later Indic use?
- How to merge near-duplicate events from overlapping windows?
- Do DVR timestamp overlays and infrared footage need special handling?

## Phase 2: tools and MCP server (Dec 12–13)

**Goal:** a small set of reliable, typed tools that both the agent and any MCP client can call.

| Tool | What it does |
|---|---|
| `search_events(query, after?, before?, k?)` | Vector search over the captions (reranked, repeats collapsed), filtered by time. Returns short lines with event handles, times and text. |
| `get_timeline(from_s, to_s)` | Events in time order, with stretches that were never captioned marked, so the agent can reason about "before", "after" and unseen time. |
| `zoom_in(from_s, to_s, question, region?)` | Re-reads the raw footage (up to 32 frames, optionally a cropped region) and asks the vision model one yes/no/unclear question, within a per-question frame budget. |
| `list_tracks(from_s, to_s, kind?)` | Tracked people or vehicles: first/last seen and how each track started and ended (replaces `track_person`: tracks fragment, so they give timing, not identity). |
| `cut_clip(from_s, to_s)` | Exports a frame-accurate, browser-playable evidence clip with ffmpeg (MCP and the web app only, not an agent tool). |

As built in Stage 5a: decision 0016, `docs/concepts/tool-design-for-llms.md`. In the single-video eval the
video is fixed by the question, so `video` is an argument only over MCP and the API.

MCP server as built in Stage 5b (decision 0018, `docs/concepts/mcp.md`): `python -m anveshan.mcp_server`,
stdio or streamable HTTP, the same five tools with byte-identical schemas, one context per session (handles
last the conversation), a 50-call / 1,600-frame Gemini zoom budget per session, every failure an `isError`
result with a ref, plus a video list, a timeline resource, clip links and an `investigate` prompt. Tested from
Claude Code on Vandalism036 (7 calls, $0.009).

Stage 7b also built `find_boundaries(from_s, to_s, action)`, which looks for the start and end of an action in numbered
frames. Alone, it fixed 16 answers and broke 13, so neither the agent nor MCP clients get it (decision 0017).

1. Implement each tool as a plain Python function with typed inputs (Pydantic) and clear error
   messages the LLM can act on ("no events found between 14:00 and 14:05").
2. Cap output size, e.g. at most 10 events per search, so tool results don't flood the agent's
   context.
3. Write a unit test per tool on two or three dev videos.
4. Wrap the same functions as an MCP server (the official Python SDK), and test them from Claude
   Desktop.

**Open design questions**

- How should keyword and vector results be combined (e.g. reciprocal rank fusion), and with what
  weights?
- Is five tools right? Fewer tools make the planner's job easier; more give it more control. Should
  `get_timeline` and `search_events` merge?
- What frame rate and resolution should `zoom_in` use, and how does it stop the agent zooming in on
  everything (cost)?
- What exactly does each tool return: raw JSON or short text? How much detail per event?
- MCP transport: stdio for Claude Desktop, HTTP for the web app, or both? (Both: decision 0018.)
- Should tools see multiple cameras now, or keep one video per question to stay in scope?

## Phase 3: plain RAG baseline and agent loop (Dec 14–16)

**Goal:** the comparison point first, then the agent.

**As built (Stages 7a and 7b, measured 2026-12-29; decision 0017).** Four systems on the same 357 dev questions, from 20
videos never used for tuning, with Gemini 3.8 Flash as planner:

| System | Right | Cost per question |
|---|---|---|
| Plain RAG (top 10 captions, one answer) | 126 | $0.002 |
| Every caption of the video, one answer | 128 | $0.002 |
| Agent, captions only | 140 | $0.014 |
| **Agent with `zoom_in` (the main system)** | **147** | $0.022 |

- The agent beats RAG by 5.9 points (95% interval +1.8 to +10.2) at about 15 times the cost.
- **Against the hypothesis above:** it does better on multi-step questions ("what happens next": 13 right of 63, against 5)
  and costs more, as expected. On single events it is ahead, but not clearly (32 of 165, against 22). On
  unanswerable questions it does **not** beat RAG (both 48 of 51).
- `zoom_in` doesn't clearly help on these questions (+2.0 points, −1.9 to +5.6). It does on details that captions leave
  out: 16 right of 20, against 7, on a set made for that purpose.
- Different from the plan below: LangChain's loop with our own limits, 60,000 input tokens per question, no `confidence`
  field, evidence cited as handles (E2, Z1), and no rule to zoom before calling something an anomaly. The local planner is
  Gemma 4 12B (0020) and comes in Stage 7c.
- Test split (1,000 questions, 50 videos): RAG 338 right, the main system 412, +7.4 points [+4.2, +10.8]. Decision 0021.

The original plan:

1. **Baseline** (half a day): embed the question, fetch the top 5 events, answer once in JSON
   (answer, time window, not_found). Everything is measured against this.
2. **Agent loop**, built with LangChain's agent API on LangGraph (changed 2026-12-26; the first plan was
   about 200 lines by hand). The steps must still be understood well enough that every one can be
   explained in an interview:
   - a system prompt describing the tools and the rules
   - native function calling where the model supports it
   - a maximum of 8 steps and a token budget per question
   - a final answer format: answer, evidence (video, start, end, clip), not_found, confidence
3. **Rules for the agent:** every claim needs a cited time window; zoom in before calling something an
   anomaly when caption confidence is low; answer "not found" when the evidence is missing.
4. **Trace** every step (tool, arguments, result, tokens, latency) to a JSONL file. Traces are the
   debugging data and feed the UI's step view.
5. Run with both planners: Gemini Flash via API, and Qwen3-8B via vLLM with its tool-call parser
   enabled.

**Open design questions**

- Native function calling, or a text-based ReAct format parsed by your own code? Which works more
  reliably with Qwen3-8B?
- Is 8 steps the right cap? What happens when it's hit: a forced best guess, or "not found"?
- Should the agent plan everything up front, or decide one step at a time?
- How does the agent turn several matching events into one answer window?
- Should the RAG baseline get the same zoom-in ability, so the comparison isolates the loop itself?
- How do you keep the prompt the same across both planners, so the comparison is fair?

## Phase 4: three-level question set (Dec 17–18)

**Goal:** questions with known answers that separate "good search" from "good investigation". All
ground truth comes from UCA's timestamps.

| Level | How it's built | What it tests | Size |
|---|---|---|---|
| 1. Single event | UCA sentences used as questions; the answer is their time window | Finding one moment | about 300 |
| 2. Multi-step | Templates over pairs of UCA events in the same video: "What happens right after A?", "Does B happen after A?" (with swapped-order negatives) | Ordering, follow-up search, checking | about 200 |
| 3. Unanswerable | Events taken from other videos and asked about a video where they never happen | Saying "not found" instead of making something up | about 80 |

1. Write the generators as code, so the set can be rebuilt exactly.
2. Use an LLM to rephrase template questions into natural language, keeping the ground-truth answer
   fixed.
3. Hand-check 50 questions across levels; drop or fix ambiguous ones.
4. Keep the dev/test split from Phase 0 and version the set in the repo.

**Open design questions**

- How to handle questions that match several events in one video ("a man walks in")? Drop them, or
  accept any matching window?
- For Level 3, how do you make sure a "never happens" event really doesn't happen, given that captions
  miss things? An LLM check plus a manual spot-check?
- Should Level 2 include counting ("how many people entered?") and person-following questions, or
  only ordering?
- Does LLM rephrasing leak hints or change meaning? How would you measure that?
- Are 300 / 200 / 80 enough to tell the agent and RAG apart with confidence (see Phase 6 on confidence
  intervals)?

## Phase 5: Indian test set labelling (Dec 19)

**Goal:** measure how a system built on US footage handles Indian footage. With 27 videos this is a
sanity check plus showcase examples, not a full benchmark. One video moves accuracy by about 4 points.

1. Write a one-page labelling guide first: what counts as a separate event, timestamps to within about
   1 second, and people described only by visible traits (clothing, position, action).
2. Label each video from scratch in the Phase 1 JSON format, plus one plain sentence per event. Don't
   pre-label with Gemini; it's one of the systems being compared.
3. Tag each video: seen or unseen in UCF-Crime's 13 categories (pet fouling is unseen),
   day/night/infrared, resolution, camera height.
4. Write 2–3 Level 1 and Level 2 questions per video, plus a few unanswerable ones.
5. Re-label 5 videos two days later without looking, and report self-agreement.
6. Keep the clips private and publish only links (where public) and labels. If any clips are client
   footage, get permission first.

**Open design questions**

- Which tool speeds up labelling: VLC/mpv plus a spreadsheet, or a small Gradio labelling app?
- Should the Indian set use the same question templates as UCA, or more realistic, hand-written
  investigation questions?
- Is it worth growing to 60–100 clips with Indian CCTV clips from YouTube, and when?
- How to report results on 27 videos honestly: per-video tables, examples, error types?

## Phase 6: benchmark harness, runs and error analysis (Dec 19–21)

**Goal:** one command that runs every configuration on every question and writes a results table.

### Metrics

| Level | Metric |
|---|---|
| 1–2 | Recall@1 at time-overlap (IoU) 0.5 and 0.7; mean overlap |
| 2 | Yes/no accuracy; an LLM judge for open answers, checked against your own scores on 50 answers |
| 3 | Correct "not found" rate; wrongful refusals on answerable questions |
| All | Cost per question, latency p50 and p99, average tool calls |

### Configurations

{plain RAG, agent} × {Gemini, Qwen3-8B as planner} × {Gemini, Qwen3-VL as vision model} = 8 runs. The
vision model decides which index is used, so only two indexes get built.

### Steps

1. Build the harness: questions in, answers and traces out, scored automatically, results saved per
   run with config and git commit.
2. Run everything on the dev split. Read 50 failures and sort them: retrieval miss, wrong caption,
   time window off, planner looping, invented answer.
3. Fix the two biggest failure types on dev only.
4. Run the test split once, and report bootstrap 95% confidence intervals next to each number.

**Open design questions**

- How to score an answer with several time windows against one ground-truth window?
- Which LLM should judge, and should it differ from the systems being judged (to avoid
  self-preference)?
- How to compare cost fairly between an API and a local GPU: price the GPU per hour, or report only
  tokens and seconds?
- Do differences between configurations hold up given the confidence intervals, or are they noise?
- Where do you stop fixing failures before it becomes overfitting to dev?

## Phases 7–8: UI, demo and write-up (Dec 22–25)

### Phase 7: UI and demo (Dec 22–23)

1. FastAPI backend: endpoints to start indexing a folder, report progress, ask a question, and serve
   clips.
2. A simple React frontend: pick a folder, watch indexing progress, type a question, and see the
   answer with playable clips and a collapsible step trace that updates live.
3. Record the MCP demo in Claude Desktop asking the same question.
4. Keep the UI plain; the benchmark is the selling point.

### Phase 8: write-up and resume (Dec 24–25)

1. README: what it is, the architecture diagram, how to run it, results tables, failure analysis,
   cost per hour of footage, and limitations.
2. A short blog post (LinkedIn or Medium) and a 2-minute demo video.
3. Resume line, filled with the real numbers: *Built Anveshan, an agentic CCTV investigation system
   (5 MCP tools, open models self-hosted with vLLM). On multi-step questions it reaches X Recall@1 vs
   Y for plain RAG, correctly refuses Z% of unanswerable questions, and costs N per hour of footage
   indexed.*

**Open design questions**

- Stream the agent's steps to the UI live (server-sent events), or show them after the answer?
- How should clips be served: cut on demand, or pre-cut when the answer is ready?
- What's the one demo question that shows the agent beating plain RAG most clearly?
- Which three numbers go on the resume, and which stay in the README?

## Schedule

![Anveshan schedule: 9 phases, Dec 8–25](images/schedule.png)

*Anveshan schedule · 9 phases, Dec 8–25*

| Phase | Dates |
|---|---|
| 0. Setup + data | Dec 8 – Dec 9 |
| 1. Indexing pipeline | Dec 9 – Dec 11 |
| 2. Tools + MCP server | Dec 12 – Dec 13 |
| 3. RAG baseline + agent | Dec 14 – Dec 16 |
| 4. Question set | Dec 17 – Dec 18 |
| 5. Label Indian videos | Dec 19 |
| 6. Benchmark + errors | Dec 19 – Dec 21 |
| 7. UI + demo | Dec 22 – Dec 23 |
| 8. Write-up + resume | Dec 24 – Dec 25 |

DSA and concept revision continue daily alongside, and fine-tuning starts Dec 26.

## Risks, glossary and sources

### Risks

- **The agent may not beat RAG on Level 1.** That's expected; the case rests on Levels 2–3. If it
  loses there too, report that honestly and explain why.
- **Qwen3-8B may struggle with tool calling.** That's a valid finding. Cap its steps so a looping run
  doesn't eat the schedule.
- **Indexing may run slow with two vision models on 120 videos.** Cut to 80 videos rather than slip
  the dates.
- **UCA annotation access isn't verified yet.** Check it on day 1; without it, Levels 1–3 need a new
  source of ground truth.

### Glossary

| Term | Meaning |
|---|---|
| VLM | Vision-language model: an LLM that also takes images or video as input. |
| RAG | Retrieve relevant pieces first, then let an LLM answer using only those. |
| Agent | An LLM in a loop that chooses tools, reads results, and decides the next step until it can answer. |
| MCP | Model Context Protocol: a standard way to expose tools so any compatible AI client can call them. |
| vLLM | An open-source server that runs LLMs fast on your own GPU behind an API. |
| IoU (temporal) | Overlap between the predicted and true time windows, divided by their combined span. |
| Recall@1 at IoU 0.5 | Share of questions where the first answer overlaps the truth by at least 50%. |
| p50 / p99 latency | Typical response time, and the time 99% of responses beat. |
| Bootstrap CI | A range showing how much a score could move by chance, given the number of questions. |

### Sources

- [UCA: Towards Surveillance Video-and-Language Understanding (CVPR 2024)](https://arxiv.org/abs/2309.13925)
- [UCA dataset repo](https://github.com/Xuange923/UCA-dataset)
- [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631)
- [vLLM Qwen3-VL usage guide](https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3-VL.html)
- [ExtrAnom (arXiv 2605.25806)](https://arxiv.org/abs/2605.25806)
- [Holmes-VAD, a related research baseline](https://arxiv.org/abs/2406.12235)
