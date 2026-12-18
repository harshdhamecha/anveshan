# 0012: Embedding model and embedded text: `bge-large-en-v1.5` on `{who} {action}, {where}`

- **Date:** 2026-12-18
- **Status:** Accepted and applied: `index.models`, `index.default_model: bge-large`,
  `index.text_template` in `configs/default.yaml`; `src/anveshan/index/embed.py`.
- **Spec:** `docs/prompts/stage4-indexing-prompt.md`. Results:
  `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`. Explainer:
  `docs/concepts/embeddings-and-similarity.md`.

## Decision

- **Default model: `BAAI/bge-large-en-v1.5`** (1,024 numbers per vector), run on CPU with `fastembed`
  (ONNX, weights in `data/models/embeddings`). The whole first Gemini build, embedding 974
  texts included, took 19 s on 16 CPU cores.
- **`Qwen/Qwen3-Embedding-0.6B` is a config option** (`qwen3-emb-0.6b`), reached over an
  OpenAI-compatible endpoint the user starts in the serving environment. If it isn't running, the first
  call fails with a message saying so. It wasn't run in Stage 4.
- **Embedded text: `{who} {action}, {where}`**, e.g. *"a person in a hooded sweatshirt and pants hits the
  glass door or window repeatedly with a handheld tool or object, in front of the building entrance"*.
  Objects, scene, phase and anomaly are columns only.
- **Query instruction applied exactly once, by our code.** bge-large:
  `"Represent this sentence for searching relevant passages: "`. Qwen:
  `"Instruct: Given a description of an event in CCTV footage, retrieve captions that describe it\nQuery:"`.
  fastembed 0.10's `query_embed` adds no prefix (a test checks this), so we call `embed` and prepend it
  ourselves. Documents get none.
- **Vectors are normalised to length 1** and checked against the model's size, so cosine similarity is
  the dot product.
- **Embedding cache** in Postgres, by (model, query or document, sha256 of the exact text sent).

## Results (dev, gated, flat, collapse on)

| Captions | Search r@5, one video | Search r@5, all videos | Random r@5 (one video / all) |
|---|---|---|---|
| Gemini | 70.1% | 42.5% | 24.6% / 0.6% |
| Qwen x2-v2 | 62.5% | 32.0% | 22.8% / 0.6% |

Reproduction of the earlier chat experiment (ungated, strict, no collapse): 0.686 / 0.424 (Gemini) and
0.578 / 0.312 (Qwen), within 0.008 of the targets.

## Alternatives considered

- **`bge-small` (the old config):** smaller and faster, but not measured here; bge-large was chosen in
  the earlier dev experiments.
- **Embedding the scene too:** the failures show cross-video confusions ("a dark car drives away"
  matches cars in other videos) that scene text might fix. It would also make every event in a video look
  alike, hurting search within one video. Not tested: it's a candidate for later.
- **Joined text of a whole window:** see 0014. It scores 5–8 points higher within one video, but it ranks
  windows (an easier task), and the agent needs events.

## Consequences

- Similarities are compressed: an unrelated caption (a dog in the snow) still scores 0.316 against a
  car break-in query. Only the ranking means anything, never an absolute threshold across queries.
- The grouping threshold (0.9) belongs to bge-large. Qwen3-Embedding has no threshold yet, and grouping
  refuses to run for it.
- Generic captions are the main failure (0014). That's a captioning and text problem more than a model
  problem.
