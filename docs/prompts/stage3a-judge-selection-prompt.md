# Anveshan — Stage 3a: Choosing the caption judge (Claude Haiku 5.5 vs Claude Sonnet 5.5)

## Context and how to work

Anveshan answers investigation questions over CCTV footage. Stages so far:

- **Stage 1** (`src/anveshan/ingest/`): per-frame signals, window tables, gating.
- **Gate evaluation** (`src/anveshan/eval/`).
- **Stage 2, captioning**: every dev window captioned by two vision models, **Qwen3-VL-8B** (local, vLLM) and **Gemini 3.8 Flash** (API), on two window grids (8 s windows every 6 s, and 4 s every 3 s). Outputs: `data/captions/<model_tag>/W{W}_S{S}/events.parquet` and `windows.parquet`, plus per-window cache files, and an HTML caption viewer.

Next, I will measure **caption recall**: the share of UCA ground-truth events that a model's captions describe. Deciding whether a caption describes a UCA sentence needs a model that understands meaning, so a **judge LLM** makes that yes/no decision. The judge must come from a vendor other than the two captioners (so not Google and not Qwen), to avoid it favouring its own model's style.

**This task chooses the judge.** Candidates: **Claude Haiku 5.5** and **Claude Sonnet 5.5**. The system picks 40 UCA events, I label them myself, both judges label the same items, and the report shows which judge agrees with me more. **I make the final choice.** The full caption-recall evaluation is a separate, later task; don't build it here, but build the judge code so that task can reuse it, and so OpenAI judges can be added later as one more client class.

Ground rules:

1. **Start in plan mode.** Read `CLAUDE.md`, `configs/default.yaml`, the settings code, the Stage 2 code and outputs (`events.parquet`, `windows.parquet`, cache files, viewer code), `eval/videos_v1.json`, and `data/annotations/uca/dev_v1.json`. Present a plan (files, data models, config keys, dependencies, the judge prompt text, the labelling page design, open questions). **Wait for my approval before writing code.**
2. **Don't make assumptions; ask.** In particular, ask me for the **exact Anthropic model IDs** and confirm the prices before using them. Batch questions.
3. **Explain as you go.** Comment the *why*. I want to understand each metric and design choice.
4. **Verify library behaviour.** Check the installed `anthropic` SDK for how to get reliable JSON (structured outputs or tool use), whether temperature 0 is supported for these models, and how prompt caching is enabled. Tell me what you found.
5. **Stay in scope.** No caption recall over the full dev set, no captioning, no retrieval. If something seems to need them, ask.
6. **Environment:** the app's uv environment at the repo root. Never touch `serving/` or `~/serving/.venv`. Ask before adding dependencies (I expect `anthropic`).
7. **Secrets:** `ANTHROPIC_API_KEY` from `.env`; never log or print it.
8. **Don't commit without asking.** Suggest commit messages at milestones.

## Step 1a — Mark the crime sentences (done by you, Claude Code, in this session — no API calls)

In a crime video, most UCA sentences describe ordinary moments ("a man enters the shop"); only some describe the crime itself. UCA doesn't mark which. The 32 crime-video events in the sample must be crime sentences, so first label every UCA sentence from the dev **crime** videos (skip normal videos).

- **Do this labelling yourself**, by reading the sentences in this session with your own model. **Do not call the Anthropic API or any other API for this step, and don't write a script that does.** This step must not use my API credits. (Code may load the sentences and write the CSV; the labelling decisions are yours.)
- **Rule:** a sentence is `crime` **only if its wording describes the abnormal act itself** — the thing that makes the video belong to its category. Everything else is `other`: what happens before (entering, walking, standing, waiting) and the aftermath (police or bystanders arriving, people gathering, someone being helped later, cleaning up).
- **What counts, per UCF category** (examples of wording, not an exhaustive list):
  - Abuse: hitting, kicking, dragging or pushing a person or animal who is not fighting back.
  - Arrest: police grabbing, restraining, handcuffing or pinning someone down.
  - Arson: setting fire, pouring fuel, throwing a lit object, flames being started.
  - Assault: one person attacking another (punching, kicking, knocking down).
  - Burglary: breaking a door, window or lock; entering by force; taking goods from a closed premises.
  - Explosion: an explosion, blast, flash, debris or fireball.
  - Fighting: two or more people exchanging blows, wrestling, brawling.
  - Road Accidents: vehicles colliding, a vehicle hitting a person or object, a vehicle overturning.
  - Robbery: threatening someone (with or without a weapon) to take money or goods; handing over money under threat.
  - Shooting: a gun being pointed, aimed or fired; someone being shot.
  - Shoplifting: hiding or pocketing goods, leaving without paying.
  - Stealing: taking someone else's bag, phone, vehicle, bike or goods.
  - Vandalism: breaking, smashing, kicking, spray-painting or damaging property.
  - In any category, a weapon being held, shown or used (gun, knife, stick or rod used to hit) counts.
- **Judge the wording of the sentence itself, not the video's story.** "The man runs out of the shop" is `other`, even right after a robbery. "Grabs a chair" is `other`; "grabs the woman's bag" is `crime`. A sentence can count as `crime` even if it matches a different category from its video's label (e.g. a fight inside a Robbery video).
- **Output:** `eval/judge/sentence_labels_v1.csv` (video, event ID, start, end, sentence, category, label, matched words). Immutable.
- **Show me:** counts by label and by category; every `crime` sentence with its matched words (or 25 random ones if there are more than 60); and the categories with zero `crime` sentences.
- Record in the manifest that these labels were made by Claude Code from sentence text, using this rule.

## Step 1b — Sample 40 events

Use the **8/6 grid only** for this task.

- **Composition:** 32 events from crime videos and 8 from normal videos.
  - **All 32 crime-video events must be labelled `crime` in Step 1a.** Never pick `other` sentences.
  - Crime events: **cover every crime category present in dev**, at least 2 events per category (13 categories × 2 = 26), then fill the remaining slots round-robin across categories. If a category has fewer than 2 `crime` events, take what exists, fill from other categories, and report it. If there are fewer than 32 `crime` events in total after exclusions, stop and tell me rather than lowering the bar.
  - Normal-video events: any events, spread across the normal videos.
  - Aim for at least 6 short events (under 2 s) among the 40, because short events are where captions most often fail. If there aren't enough, report how many there are.
  - At most 3 events per video, so the sample isn't dominated by a few videos.
- **Exclude and count:** events with no window overlapping them (a grid loss, not a caption question), and events where either model's overlapping windows all failed (no caption to judge).
- Random selection within these constraints, with a **fixed seed from config**. Show me the sample summary (counts by category, by duration bucket, by video) before moving on.
- Save as `eval/judge/sample_v1.csv` (event ID, video, category, start, end, duration, sentence, anomaly label from Step 1a). **Immutable**: a new sample means a new version file, never an edit.

## Step 2 — Build the 80 items

Each event is judged once for each captioning model, so **40 events × 2 models = 80 items**.

For each item:

- **Overlap rule:** include every window that overlaps the event by at least `min(1 s, event duration)`.
- **Captions shown:** all caption events from those windows, in time order, each formatted as `[window 00:36–00:44, late] who — action — objects — where`. Include each window's `scene` line. If a window had zero events, show it as "no events".
- **Blinding:** never include the model name, model tag, or anything that reveals which model wrote the captions, in either the judge input or the labelling page. Give each item a random ID. Keep a private mapping file (`items_key.csv`: item ID → event ID, model) that only the report step reads.
- **Order:** shuffle the item order with the fixed seed so Qwen and Gemini items are interleaved.
- Save the items as `eval/judge/items_v1.jsonl` (immutable, like the sample).

## Step 3 — Labelling page for me

A static HTML page, `runs/judge_select/label.html` (plain HTML, CSS and vanilla JavaScript; no frameworks, no external assets), for labelling the 80 items:

- One item per screen with next/previous buttons and a progress counter (e.g. "23 / 80").
- Shows: the UCA sentence and its time, the **clip of the event span** (reuse or generate a preview clip covering the overlapping windows, as the Stage 2 viewer does), and the captions exactly as the judge will see them.
- I choose **Described / Not described / Unsure**, with an optional note.
- **The labelling guide at the top** (the same definition the judge gets; see Step 4): *"Described" means at least one caption event describes the same action, done by the same kind of actor, clearly enough that someone searching for the UCA sentence would accept it. Wording can differ ("man in black jacket" ≈ "person in dark clothing"). A vaguer caption ("two people near the entrance") does not count. Extra caption events don't matter.*
- Answers are kept in the page while I work (in memory, with a save-to-file button as backup) and exported as `labels_v1.csv` via a download button. Wrap any browser storage use in try/except-style guards; don't depend on it.
- **No judge output appears on this page.** I label without seeing what the judges said.

## Step 4 — Judge

- **Prompt file:** `docs/prompts/judge_v1.md` (versioned; any edit means a new version file). System part: the task, the exact "described" definition above, and the output rules. User part: the UCA sentence and the formatted captions. Propose the text in your plan.
- **Output (JSON):**

```json
{
  "described": true,
  "matched_event": 1,
  "actor_ok": true,
  "action_ok": true,
  "object_ok": true,
  "reason": "short justification, at most 25 words"
}
```

  `matched_event` is the number of the caption event that matches, or null. The three `_ok` fields are null when `described` is false. These per-field checks are diagnostic only (I won't label them, so they aren't validated here).
- **Settings:** temperature 0 if supported; **no extended thinking**; cap output tokens; reliable JSON via the SDK's structured-output or tool-use mechanism (whichever you verified); one retry on invalid output, then record the failure.
- **Prompt caching** for the fixed system part.
- **Model IDs and prices from config.** Judges listed in config as a list, so adding a model is a config change. Prices to confirm with me: Haiku 5.5 $0.10 input / $0.50 output per million tokens; Sonnet 5.5 $2 / $10.
- **Code structure:** a `Judge` interface (`judge(item) -> JudgeResult`) with an `AnthropicJudge` class, in `src/anveshan/eval/judge.py`, so an `OpenAIJudge` can be added later without touching anything else. The later caption-recall task will import this module.
- **Cache** each result by hash of (judge model ID, judge prompt version, item content). Record per call: input, cached input and output tokens, latency, retries, raw response.
- **Self-consistency:** run each judge **twice** on all 80 items (the second run bypasses the cache with a run tag). Report how often each judge agrees with itself.

## Step 5 — Guard against peeking

`run` may call the judges at any time, but the **report step refuses to run until `labels_v1.csv` has a label for all 80 items** (Unsure counts as a label). Judge outputs are stored without being printed or summarised before then. Print only progress and token counts while running.

## Step 6 — Report

`runs/judge_select/<run_id>/` with `manifest.json` (git commit, config, model IDs, judge prompt version, sample and items file hashes, package versions) and:

- `report.md`, per judge:
  - **Agreement with my labels:** count and percentage over items I didn't mark Unsure (state how many were Unsure).
  - **Cohen's kappa**, with a one-line explanation: agreement corrected for chance. If most items are "described", a judge that always says yes scores high raw agreement but near-zero kappa.
  - **Confusion matrix** and the split of errors: **too lenient** (judge said described, I said not) versus **too strict**.
  - **Errors by captioning model** (unblinded here, using `items_key.csv`): how many errors on Qwen items versus Gemini items, and in which direction. A judge whose errors consistently favour one model's captions is biased in exactly the way that matters.
  - **Self-consistency** across the two runs.
  - **Cost:** actual cost of this task, and the projected cost of the full dev caption-recall evaluation (about 400 events × 2 models × 2 grids ≈ 1,600 calls), at standard and Batch API prices.
  - Latency p50 and p99.
- `disagreements.csv` and a section in `report.md`: every item where a judge disagreed with me — sentence, captions, my label and note, the judge's answer and reason, and which model wrote the captions.
- **A recommendation, printed but not acted on**, using this rule: prefer the judge with the higher kappa; if the two are within 2 items of each other on agreement, prefer the cheaper one; flag any judge whose errors favour one captioning model by more than 2 to 1, or whose self-consistency is below 95%; flag both if agreement is below 85% (then the judge prompt needs work, and must be re-checked on a **fresh** sample, `sample_v2`, not the same 40).

## Command line

Propose final names; something like:

```bash
# Step 1a has no command: you label the sentences yourself in this session.
uv run python -m anveshan.eval.judge_select sample   # Steps 1b–2, reads sentence_labels_v1.csv, prints the sample summary
uv run python -m anveshan.eval.judge_select label    # Step 3, builds label.html
uv run python -m anveshan.eval.judge_select run      # Step 4, both judges, two runs each
uv run python -m anveshan.eval.judge_select report   # Step 6, only after labels are complete
```

## Tests (pytest; mock the Anthropic client, never call the real API in tests)

- Sentence labels file: every dev crime-video sentence has exactly one label, only `crime` or `other`; no normal-video sentences.
- Sampler: deterministic with the seed; meets the composition rules; **every crime-video event in the sample is labelled `crime`**; stops if fewer than 32 are available; excludes and counts the right events.
- Overlap rule, including events shorter than 1 s.
- **Blinding:** no model name or tag appears anywhere in judge inputs or `label.html`.
- Items file: 80 items, each event appears exactly twice (once per model).
- Report guard refuses incomplete labels.
- Agreement, kappa and confusion matrix on hand-worked examples (including the always-yes case).
- Cache hit skips the client call; the self-consistency run bypasses the cache.
- Invalid JSON triggers exactly one retry, then a recorded failure.

## Report back to me

1. The SDK findings (JSON method, temperature, caching) and the model IDs and prices you need confirmed.
2. The sentence labelling summary (Step 1a), then the sample summary, before building items.
3. The path to `label.html` and a note that it's ready. Then stop and wait for my labels.
4. After I've labelled and you've run the report: the per-judge numbers, the recommendation, and anything surprising in the disagreements.
5. Suggested commit messages.
