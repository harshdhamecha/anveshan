# Tool design for LLM agents

An agent is only as good as what its tools tell it. A planner never sees our database or our footage: it
sees a tool list (names, descriptions, argument schemas) and, after each call, a few lines of text. Both are
prompt. This doc explains how Anveshan's tools are shaped and why, with numbers from the Stage 5a dev run.

- Code: `src/anveshan/tools/` (`registry.py` is the entry point: `await call_tool(ctx, name, args)`)
- Prompts: `docs/prompts/tools_v2.md` (every description; v1 kept), `docs/prompts/zoom_v1.md`
- Decision: `docs/decisions/0016-agent-tools.md`
- Results: `runs/tools/eval/dev/20261221-165803_bc12d68/summary.md`
- Try them yourself: `uv run python -m anveshan.tools try --video Abuse037_x264 --vision gemini`

## 1. Schemas are prompts

The planner chooses a tool from its description and fills arguments from the argument descriptions and
types. So:

- **Every word is versioned.** All descriptions live in `tools_v<N>.md`; numbers in braces (`{zoom_max_frames}`)
  are filled from config so the text can't drift from the settings. A snapshot test
  (`tests/snapshots/tool_schemas_v1.json`) fails on any change, so a schema change is reviewed like a prompt
  change. Gemini and Qwen get byte-identical text, otherwise the planner comparison measures the prompts.
- **Hide what the LLM must not choose.** `search()` needs a caption tag, window set, embedding model,
  reranker. None is an argument: they live in a `ToolContext`. If the planner could pick the caption tag, it
  could search the wrong index and the 2×2 grid would mean nothing. The *vision role* fixes both the caption
  set and the zoom model, so "Qwen captions + Gemini zoom" can't happen by accident.
- **Flat, basic arguments.** Strings, numbers, a small string enum; no nested objects, no `anyOf`. Small
  models served through a text-to-call parser (vLLM's hermes) get these right far more often, and Gemini's
  function declarations only accept a subset of JSON Schema anyway. With a fixed video, `video` is removed
  from the schema rather than made optional: an argument that must always be the same is one more chance to
  get it wrong.
- **Say what the tool can't know.** The search description says captions are automatic, per 8 s window, can
  be wrong, and that some stretches were never captioned. Without that, a planner treats "no results" as
  "it didn't happen".

## 2. Short text out, typed data kept

Each tool returns a Pydantic result (for tests, traces, the UI, MCP's structured content) and a `render()`
that is what the planner reads:

```
search "a dog in the snow" in Abuse037_x264: 2 results, best first
E1  42.0–50.0 s (middle)  a dark-colored dog walks and rolls on the snow-covered ground, in the center of the snowy driveway
E2  0.0–8.0 s (early)  A small dog runs across the snowy yard toward parked vehicles, in the center of the snowy yard
```

- **Why lines, not JSON:** JSON repeats every key on every row. Ten events cost ~600 tokens as JSON and
  ~250 as lines.
- **Seconds with one decimal, never `mm:ss`:** LLMs do arithmetic on `mm:ss` badly ("10 s after 1:55"), and
  scoring is in seconds anyway.
- **Handles, not keys:** the real key `gemini-3.8-flash|W8_S6|Abuse037_x264|12|0` is ~25 tokens a small
  model will mangle when copying it back. `E1` is one. The same event keeps its handle for the whole question.
- **Truncation is always announced:** `showing the first 20 … call again with from_s=…`. A silent cut
  looks like "that's everything".

### The token maths (G5, chars / 4 as an estimate)

| Tool | p50 | p90 |
|---|---|---|
| search_events | 210 | 280 |
| get_timeline (whole video) | 620 | 946 |
| list_tracks (whole video) | 141 | 449 |
| zoom_in (template) | — | ~130 |

A planner context: system prompt ~1,500 + tool schemas ~1,300 + 8 steps × (946 worst output + 60 for the
call) ≈ **10.9k tokens**. That is under the 12k we budget for the Qwen planner (the GPU's KV cache sets the
real limit, see decision 0016's open items), so the caps stay. If a cap went up, this sum is the thing to
recheck.

## 3. Three kinds of failure

| Kind | Example | Planner sees | In the eval |
|---|---|---|---|
| Usage error (planner's fault) | span past the end, budget spent, unknown argument | `error: from_s=200.0 is past the end; the video is 134.2 s long` | counts against the agent |
| Model-output error | the vision model returned invalid JSON twice | `error: … No frames or calls were taken from the zoom budget; retry once …` | a planner can recover |
| Infrastructure error | vLLM down, Postgres gone, ffmpeg missing | **nothing**: raised to the harness | question marked as infra failure, rerun |

Every usage error says what to do instead; "invalid argument" alone teaches the model nothing. Validation
errors name the field: `bad arguments: query is required; qury is not an argument of this tool`.

The third row matters most for honest numbers: if a server hiccup were shown to the planner, the agent
would "answer" without evidence and we'd score the infrastructure as the agent's mistake.

## 4. Coverage gaps: "not captioned" ≠ "nothing happened"

The activity gate (decision 0010) skips windows with no tracked activity; some windows fail captioning.
`get_timeline` marks every stretch with no captioned window:

```
14.0–24.0 s  [not captioned: no activity detected]
24.0–32.0 s  [captioned, nothing notable]
32.0–36.0 s  [not captioned: captioning failed]
```

A moment counts as covered if *any* captioned window covers it. Windows are 8 s long every 6 s, so they
overlap by only 2 s: **one skipped window leaves a 4 s hole** (window 3 = 18–26 s skipped, neighbours end at
20 s and start at 24 s). On test, skipped windows were never captioned, so they have no row at all; on dev
they are stored with `gate_kept = false`. The tool treats both the same (a test covers both).

This is where an agent can beat plain RAG: RAG never learns that a stretch was unseen; the agent can see the
gap and `zoom_in` on it.

## 5. Zoom: a budget in frames

`zoom_in` is the expensive tool (a vision-model call with video). It needs a limit, and the limit's unit
matters.

- **Why not tokens:** the same 32 frames cost ~2.3k input tokens on Gemini (LOW, measured in the smoke run)
  and ~6k on Qwen at 2× upscale. A token budget would give one vision model 2–3× the zooms of the other.
  Frames are model-neutral.
- **Per call:** `frames(span) = min(32, round(span × 5))`:

  | span | 2 s | 4 s | 8 s | 16 s |
  |---|---|---|---|---|
  | frames | 10 | 20 | 32 | 32 |
  | effective fps | 5 | 5 | 4 | 2 |

  Short zooms are dense ("look closely at this moment"); long ones are capped.
- **Per question:** 96 frames and 4 calls. Every answer ends with the remaining budget, computed by the same
  function: `frames left: 64 → fits 2 zooms of 16 s, 2 of 8 s, or 3 of 4 s; zoom calls left: 3` (a test
  checks the "fits" line against what the budget really allows).
- **Cache hits are charged too**, so the agent behaves the same on a cold and a warm cache; they just cost $0.
- **Qwen's fixed 2 fps:** vLLM resamples every video to 2 fps and refuses per-request overrides. To show
  Qwen 20 frames of a 4 s span, the clip is encoded to *play* at 2 fps (10 s long): every frame is kept,
  time is stretched 2.5×. So the prompt never asks the model for timestamps; it answers with a phase
  (early / middle / late / throughout), like the captions.
- **Spatial zoom:** sources are 320×240; a person is often ~30 px tall. `region` crops a third of the frame
  or a track's area (union of its boxes, padded by 10% of the frame) and enlarges it to 640 px.
- **Answer shape:** `{evidence, answer: yes|no|unclear, phase}`. Evidence comes first so the model describes
  before concluding; `unclear` lowers the pull towards "yes" on a leading question.

How to tell if zoom is worth it (G3): ask the same yes/no question three ways (captions only, zoom only,
combined) over the true span and over two kinds of negatives, and measure the **rescue rate** (positives
the captions missed that zoom gets) against **false yes added** (negatives the captions rejected that zoom
accepts). Not run yet at scale (cost guard, server); see the decision record.

## 6. Tracks: boundaries, not identity

ByteTrack follows boxes by position and overlap only. On low-resolution CCTV at 5 fps it breaks people
into fragments (G4):

| person tracks | count | median length | share < 4 s |
|---|---|---|---|
| raw | 934 | 2.0 s | 64% |
| after joining | 685 | 3.0 s | 55% |

So "everywhere this person appears" isn't available. **Re-identification** would fix it: a model turns each
person crop into an appearance vector, and fragments with similar vectors are joined, even across an
occlusion. It needs a Stage 1 rerun and works badly on 30 px crops, so it's out. Instead `list_tracks`:

- joins fragments by gap (≤ 1.5 s) and place (≤ 10% of the frame diagonal), marked "possibly the same";
- says how a track ended: at a frame edge ("exited (right edge)": probably left) or mid-frame ("lost
  mid-frame": usually occlusion or a missed detection);
- gives first/last seen to 0.2 s.

Do track boundaries time events better than window edges? Barely: a person-track boundary lies within ±8 s
of 85% of UCA start/end times, with median distance 0.70 s, exactly the median distance to the nearest
window edge. The track boundary is closer for 43% of them, against 33% when the GT times are shifted at
random (what the density of boundaries alone gives). A small real signal, not a precise clock. Pair it with
zoom to check.

## 7. ffmpeg: why the evidence clip is re-encoded

H.264 stores a few full pictures (keyframes) and, between them, only changes. A file can only *start* on a
keyframe. `ffmpeg -c copy` (stream copy, no decoding) must therefore start the clip at the keyframe before
the requested time: ask for 52.0 s, get 48.3 s. `cut_clip` puts `-ss` before `-i` and re-encodes: ffmpeg
seeks to that keyframe, decodes forward, drops frames before 52.0 s and encodes from the exact frame (a
test checks the first frame). `-pix_fmt yuv420p` and `-movflags +faststart` (the index at the start of the
file) make the clip play and stream in any browser.

## 8. Checks that tools don't drift

- **G1:** `search_events` returned exactly the same events, in the same order, as `index.search.search` for
  all 478 dev queries (239 sentences × 2 caption sets), and the same top 5 as Stage 4's run. The RAG
  baseline will call the same function, so agent vs RAG differences can't come from a different search.
- **G2:** does the reranker's score separate "the event is in this video" from "it isn't"? Yes (AUROC
  0.93–0.94), but plain cosine does just as well, and that's not the agent's question: it searches one
  video, where the answer is almost always somewhere. There, a *wrong* top hit still scores a median 0.98,
  and the score separates right from wrong top hits only weakly (AUROC 0.60–0.65). So `show_score` is
  off even though the agreed rule passed: a number the planner can't trust is worse than none. A
  pre-registered rule is only as good as its negatives; pick negatives that match how the number is used.
- **G3:** zoom vs captions on 10 videos: zoom said yes on 56% of true events (people crop) vs 24% from
  captions, with ≤4% yes on negatives. Cropping to where people are beat the whole frame (56% vs 48%), so
  a zoom with no `region` now crops there (`tools_v2.md`).

## Interview questions

1. *Why doesn't your search tool let the model choose which caption index to search?* (The fairness of the
   2×2 comparison, and one fewer way to fail; the vision role in the context fixes it.)
2. *How do you stop a vision model from confirming whatever the agent asks?* (`unclear` as an answer,
   evidence before the answer, no leading context such as captions in the zoom prompt, and measuring false
   yeses on two kinds of negatives.)
3. *Why are ByteTrack IDs used for timing rather than identity, and what would identity need?* (Median
   person track 2 s; re-identification by appearance embeddings, which needs a perception rerun and larger
   crops.)

Your answers:

1.
2.
3.
