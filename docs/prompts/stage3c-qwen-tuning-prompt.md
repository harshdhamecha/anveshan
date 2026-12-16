# Stage 3c — Qwen3-VL-8B captioning: tuning experiments

## 0. How to work (read first)

- **Run unattended.** Don't stop for my review at any point, from the start through the final confirmation (section 8). Read the repo, write a short plan into `summary.md`, then build and run everything. I review once, at the very end (section 10). Every place below that says "show me" means "write it into `summary.md`".
- **Hard blockers are the only exception.** Stop and ask only if you can't go on without breaking a rule in this prompt: the vLLM endpoint is down or serving the wrong model, a required file or setting is missing, a secret is missing, or the next step would need a change to `serving/`, `eval/*_v<N>.json` or test-video data. Don't invent a substitute for a missing file or setting.
- **Ambiguity is not a blocker.** If something is ambiguous, choose the most conservative reading, keep going, and log the choice in `summary.md` under "Decisions made without review" (what, why, and what would change if I disagree).
- **Explain in the summary.** I'm learning while building. For each design choice or result, write 2–3 sentences in `summary.md` on what it is and why, with a concrete example from our data.
- **Strict scope.** This stage only: re-captioning dev windows with Qwen under different settings, and scoring them with Stage 3b's metrics. No indexing, retrieval, agent or MCP work, no changes to Stage 3b's metric definitions. Ideas for later go in `summary.md` under "Notes for later".
- **Environment.** Use the app uv env at the repo root. **Never touch `serving/` or `~/serving/.venv`**, not even to read-then-edit. You may *read* `serving/serve.sh` to learn settings (e.g. max model length). **I start and stop vLLM myself** (`serving/serve.sh vl8b`). Before each run, check that the endpoint on localhost:8000 is up and serving the expected model. If it isn't, stop and ask me (hard blocker).
- **Secrets** come from `.env`. Never print them or write them into logs or manifests.
- **Never commit without asking me.**
- **Don't over-engineer.** One small experiment runner plus config files. No experiment-tracking framework.

## 1. Goal

Find the best Qwen3-VL-8B captioning setup on dev, changing one factor at a time, then confirm it once on videos it wasn't tuned on. Then compare it fairly with Gemini.

- **Test videos stay untouched.** Don't read any test-video data.
- **8/6 grid only, dense captions (no gate).**
- **Reuse Stage 3b's code** (`src/anveshan/eval/caption_metrics.py` or wherever it lives) for every metric. Don't reimplement it. The judge is the same pinned Sonnet 5.5 config, the same judge prompt version, and the same judge cache.

## 2. Tuning/check split

1. Split the 32 dev videos into **12 tuning** and **20 check** videos, **stratified by category**, with a fixed seed. Make sure both sets contain normal videos (at least 3 in tuning) and that tuning covers as many of the 13 anomaly categories as 12 videos allow.
2. Write the split to `eval/dev_tuning_split_v1.json` (immutable).
3. Write the split (videos, categories, event counts, anomaly-event counts) into `summary.md` and go on. Don't wait for approval.
4. **All iteration uses only the 12 tuning videos.** The 20 check videos are captioned only in the final confirmation (section 7).

## 3. Experiment runner

- Each experiment is a small config file (e.g. `configs/experiments/qwen_tune/<run_name>.yaml`). It contains the prompt version, input settings (fps, resolution), sampling settings and max events. Everything not listed is inherited from the Stage 2 Qwen settings.
- **Caption cache** keyed by (model, prompt version, input settings, sampling settings, window ID), so a rerun never re-captions.
- **Folder layout.** One session folder per tuning session, one subfolder per experiment:
  ```
  runs/tuning/qwen/<YYYY-MM-DD_HHMM>/          # created once, when the session starts
      summary.md
      r0_v1-baseline/  r0_v1-rerun/  r0_judge-repeat/
      r1_prompt-v2/  r1_prompt-v3/  r1_prompt-v4/  [r1_prompt-v5/]
      r2a_fps-1/  r2a_fps-4/  r2b_res-2x/
      r3a_temp-0.3/  r3b_presence-on/
      r4_maxev-<n>/
      check_v1/  check_final/
  ```
  The experiment name is `<round>_<factor>-<value>` and names only what changed from the incumbent. The full settings live in that experiment's config and manifest. If a session is interrupted and resumed, keep using the same session folder.
- Each experiment folder holds its `config.yaml` (a copy of the config used), `manifest.json` (git commit, config, prompt file hash, split version, judge config, vLLM model and settings as reported by the endpoint) and all its metric outputs.
- Outputs must have the **same schema as Stage 2** (`scene` + events `{who, action, objects, where, phase, anomaly}`), so Stage 3b's code runs unchanged.
- **Before each run**, log (to the experiment folder and `summary.md`): number of windows, estimated visual tokens per window, estimated GPU time, estimated judge calls and judge cost.

## 4. What each run reports (on the tuning videos)

**Decision metrics:**
- caption recall
- events per window

**Watch metrics** (not part of the keep rule; flag anything alarming):
- hallucination proxy, reported as a raw count of flagged quiet windows (e.g. "2/8"), not only as a percentage. The tuning videos have very few quiet windows, so one window moves the percentage by 10+ points; the quiet windows are the same in every run, so counts compare directly. Flag any run that has more flagged windows than the incumbent, and list them.
- anomaly-event recall and normal-video false alarms per hour (with only ~3 normal tuning videos this is very rough; say so)
- output validity and retries
- outputs that hit the max-token limit or show repetition loops (counted as invalid)
- GPU time per hour of footage (from wall-clock time)

Also report the win/loss event counts against the current incumbent (events the new run described and the incumbent missed, and the reverse).

## 5. Round 0 — noise floor (do this first)

**Why:** Qwen samples with temperature > 0, so two runs with *identical* settings produce different captions. The judge also isn't perfectly repeatable. If identical settings already move recall by ±3 points, then "+3 points" in a later round could be pure chance.

1. **Baseline v1:** Stage 2 already has v1 captions for the tuning videos. Score them; don't re-caption.
2. **Rerun v1** once with identical settings (fresh captions; bypass the cache with a different run seed) and score it.
3. **Judge repeat:** rejudge the Stage 2 v1 captions once with the cache bypassed. Report the share of events whose verdict flipped.
4. **Noise floor** = the absolute differences between the two v1 runs, for each decision metric. Also report the difference in flagged quiet windows (a count) and the number of quiet windows on the tuning videos.
5. Compute the keep thresholds exactly as section 6 defines them, write them into `summary.md`, and go on to Round 1.

If the rerun's validity or token counts differ clearly from Stage 2's, the serving setup may have changed since Stage 2. Treat that as a hard blocker: stop and ask before any later round.

## 6. Keep rule

A change replaces the incumbent only if **both** hold, compared with the incumbent on the tuning videos:

- caption recall rises by **≥ max(3 points, 2 × the Round 0 recall noise floor)**
- events per window rise by **≤ 0.5**

If the noise floor makes these thresholds unreachable, say so plainly in `summary.md` and keep applying them as written; don't quietly loosen them. Ties or near-misses: **keep the incumbent** (it's the simpler or already-tested setup). Also report the paired-bootstrap CI over the 12 videos for the recall difference. It's for information only, not a gate (12 videos give wide intervals).

**After each round, apply the keep rule yourself, record the winner and why in `summary.md`, and start the next round from that winner.** Don't stop for my decision. Implement the keep rule in code (section 9's test), so the choice is mechanical, not a judgment call.

## 7. Rounds (one factor at a time; each round starts from the previous round's winner)

### Round 1 — Prompt
Prompts are new versioned files next to v1 (e.g. `caption_v2.md` …). Never edit `caption_v1.md`. Copy each new prompt's full text into `summary.md` (an appendix is fine), then run it.
- **v1:** baseline (already scored in Round 0).
- **v2:** v1 + "first list every person and vehicle in the clip, then say what each one does."
- **v3:** v1 + two worked examples: one busy scene with several events, one empty scene whose output is an empty event list. Examples are **text only** (a short written description of the scene, then the expected JSON). Draft them from **tuning-video windows only, never check videos**, and record which windows they came from in `summary.md`.
- **v4:** v2 + v3's examples.
- **v5: don't run it in this session.** (v4 + the list of the 13 anomaly types.) In the final report, say whether you'd recommend running it next, given the v1–v4 results.

### Round 2 — Input
- **2a, fps:** 1 and 4, versus the incumbent's 2.
- **2b, resolution:** native 320×240 versus 2× upscale, at Round 2a's winning fps.
- Before running, compute visual tokens per window plus prompt tokens for each setting, and compare them with the max model length in `serve.sh` (read only). Write the numbers into `summary.md`. If a setting doesn't fit, **skip it**, record it as "skipped: doesn't fit max model length" with the numbers, and treat the incumbent as the winner of that comparison. Don't change any limit.

### Round 3 — Sampling
- Read Qwen3-VL-8B-Instruct's recommended generation settings from the model's own `generation_config.json` / model card files on disk and record them (with the file path) in `summary.md`. Don't use values from memory. If they aren't on disk, that's a hard blocker.
- **3a:** recommended settings versus temperature 0.3, other settings unchanged. **Never temperature 0** (it caused repetition loops before).
- **3b:** presence penalty off versus on, at the value the model card recommends. If it gives none, skip 3b and record why.

### Round 4 — Max events per window
- 3 versus 5. Record what v1 currently uses (Stage 2's manifest) in `summary.md`; the experiment is the value v1 doesn't use.

### Optional — Qwen3-VL-8B-Thinking
**Don't do this.** `serve.sh` has no mode for it, and you may not change `serving/`. If I add it later, it's one run with the final prompt.

**Expected total:** about 10 Qwen runs on the 12 tuning videos.

## 8. Final confirmation (20 check videos, once)

Run this right after Round 4, without waiting for me.

1. Caption the 20 check videos with the **final Qwen setup**. v1 captions for them already exist from Stage 2.
2. **Gemini fairness run:** caption the 20 check videos with Gemini 3.8 Flash using the **final Qwen prompt and the same input video** as Qwen's final setup. Keep Gemini's Stage 2 thinking level (low) and media resolution. Gemini's other levers are not tuned in this stage.
3. Report on the check videos, with paired bootstrap over the 20 videos:
   - Qwen v1 vs Qwen final (did the tuning hold up on unseen videos?)
   - Gemini v1 vs Gemini with the final Qwen prompt
   - Qwen final vs **Gemini's better of the two** (its own best prompt among those tried)
4. **Gemini output location:** `runs/tuning/gemini/<YYYY-MM-DD_HHMM>/<qwen-experiment-name>/`, where `<qwen-experiment-name>` is exactly the name of the Qwen experiment whose prompt and input settings Gemini borrowed (e.g. `r4_maxev-5`). Its manifest also records the full path of that Qwen experiment folder. Gemini v1 on the check videos already exists in Stage 2's outputs; read it from there rather than copying it.
5. **Gemini cost.** Before the run, estimate the cost on the actual check windows at the steady-state price ($1.50 / $7.50 per 1M tokens, thinking tokens included), log it in `summary.md`, and run without waiting. Only if the estimate is more than 25% above Stage 2's Gemini cost for the same 20 videos, stop and ask (hard blocker).
6. **Stop after this.** Don't run anything on test.

## 9. Outputs

- Qwen experiment folders as in section 3; the Gemini folder as in section 8.
- `runs/tuning/qwen/<YYYY-MM-DD_HHMM>/summary.md` (one per session; it also links to the Gemini folder):
  - the split
  - the noise floor and thresholds
  - one table per round (all metrics, winner and why)
  - the final setup in full
  - check-video results
  - Qwen vs Gemini, updating the headline sentence: "Qwen reaches X% of Gemini's caption recall at zero per-call cost, vs $Y per camera-day for Gemini"
  - caveats (12 tuning videos, few normal videos, text-only examples)
  - Notes for later
- **Tests** (pytest, small): the split is stratified and deterministic; the cache key changes when any setting changes; the keep rule is implemented exactly as written in section 6.

## 10. Order of work and the one stop point

1. Plan, split, runner and tests, Round 0, Rounds 1, 2a, 2b, 3a, 3b, 4, then the final confirmation (section 8): **all without stopping** (except hard blockers, section 0).
2. **The only stop: at the very end.** Send me one report containing:
   - **One comparison table with every experiment** (one row each: r0 baseline, r0 rerun, r0 judge repeat, and every Round 1–4 run including skipped ones). Columns: experiment name, what changed, incumbent it was compared against, caption recall (and its difference vs the incumbent with the bootstrap CI), events per window, hallucination proxy as count and %, anomaly-event recall, normal false alarms per hour, validity / retries / max-token or loop failures, GPU time per footage hour, win/loss events vs the incumbent, keep-rule verdict (kept / rejected / skipped, and which condition decided it).
   - The noise floor and the thresholds used.
   - The final setup in full.
   - Everything under "Decisions made without review", and any alarming watch metrics.
   - The check-video results and Qwen-vs-Gemini comparison (section 8), with the Gemini cost actually spent.
   - Your recommendation on v5.
3. Show me `summary.md`. **Don't commit; ask.**
