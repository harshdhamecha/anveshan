# 0008: Caption judge for caption recall

- **Date:** 2026-12-12
- **Status:** Accepted. Agreement is below the 85% floor set in the spec; accepted with that
  known, because the remaining gap is mostly label noise (see Consequences).
- **Spec:** `docs/prompts/stage3a-judge-selection-prompt.md`.

## Context

Caption recall (the share of UCA events that a captioning model's captions describe) needs an LLM
judge that answers "described / not described" for each event. The judge must not come from Google
or Qwen, whose models are the ones being judged. Candidates: Claude Haiku 5.5 and Claude Sonnet 5.5.

The judges were compared on 40 dev events (31 crime + 9 normal; no events under 2 s were usable),
each judged against the captions of both captioning models: 80 blinded items, hand-labelled.

## Decision

**Judge:** `claude-sonnet-5-5` with prompt `docs/prompts/judge_v3.md`
(`judge.selected`, `judge.prompt_version: 3` in `configs/default.yaml`).
Effort `medium`, thinking off (`between_tools`), structured JSON output, default sampling
(the API rejects a temperature setting on this model).

**Rule the judge applies (v3):** an event is described when a caption shows a matching actor doing
the main action or a close form of it, so that a search for the event would land on this moment.
Wording, exact verb, clothing, counts and roles may differ. An approach, lead-up, aftermath or
captions that are merely "consistent with" the event do not count.

## Results (`runs/judge/selection/prompt_v<N>/`)

| Judge · prompt | vs labels_v1 | kappa | lenient / strict | vs blind labels_v2 | self-consistency |
|---|---|---|---|---|---|
| Haiku 5.5 · v1 | 66.2% | 0.33 | 10 / 17 | 70.0% | 97.5% |
| Sonnet 5.5 · v1 | 62.5% | 0.29 | 4 / 26 | 71.2% | 97.5% |
| Sonnet 5.5 · v2 | 68.8% | 0.36 | 15 / 10 | 67.5% | 93.8% |
| **Sonnet 5.5 · v3** | **72.5%** | **0.45** | 9 / 13 | **76.2%** | **98.8%** |

Run folders: v1 `20261212-134853_8eba9aa`, v2 `20261212-175621_305adc8`, v3 `20261212-181926_305adc8`.

- Errors are balanced across captioning models (Gemini 4 lenient / 6 strict, Qwen 5 / 7), so the
  judge does not favour either.
- Cost: about $0.0028 per call; the projected 1,600-call dev caption-recall eval costs about $4.40
  ($2.20 with the Batch API).

## Process notes

- `labels_v1.csv`: first-pass labels with the video visible. `labels_v2.csv`: blind re-label of
  37 disputed + 37 control items, each answered before the judges' answers were shown (scored on
  the blind answer). After the reveal, every change moved toward a judge, which is why the
  post-reveal labels are not used for scoring.
- Prompts v2 and v3 were tuned on the same 40 events they were scored on; the user chose not to
  hold out a second sample. To limit the bias, v3's worked examples and rule examples are generic
  rather than near-copies of these events (v2 had several, which inflated its score).

## Consequences

- 85% agreement is out of reach against these labels: on re-labelling, about a quarter of the
  labels changed, and on the 61 labels that stayed the same Sonnet v3 agrees 82%. Treat caption
  recall numbers as having roughly this level of judge noise; differences between captioning
  models of a few points are within it.
- Any change to the rule needs a new prompt file (`judge_v4.md`) and a new run, because the prompt
  version and hash are part of the judge cache key.
- Haiku 5.5 was not re-tested with v3; it is about 18× cheaper and could be checked later for
  about $0.02 if cost becomes a concern.
