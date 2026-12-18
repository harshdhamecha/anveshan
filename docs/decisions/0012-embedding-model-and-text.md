# 0012: Embedding model and embedded text: `bge-large-en-v1.5` on `{who} {action}, {where}`

- **Date:** 2026-12-18
- **Status:** Accepted and applied; confirmed 2026-12-18 by a model, text and instruction comparison
  (below). `index.models`, `index.default_model: bge-large`,
  `index.text_template` in `configs/default.yaml`; `src/anveshan/index/embed.py`.
- **Spec:** `docs/prompts/stage4-indexing-prompt.md`. Results:
  `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`; comparison:
  `runs/index/experiments/embeddings/dev/20261218-124249_e925b92/summary.md`. Explainer:
  `docs/concepts/embeddings-and-similarity.md`.

## Decision

- **Default model: `BAAI/bge-large-en-v1.5`** (1,024 numbers per vector), run on CPU with `fastembed`
  (ONNX, weights in `data/models/embeddings`). The whole first Gemini build, embedding 974
  texts included, took 19 s on 16 CPU cores.
- **`Qwen/Qwen3-Embedding-0.6B` is a config option** (`qwen3-emb-0.6b`), reached over an
  OpenAI-compatible endpoint the user starts in the serving environment. If it isn't running, the first
  call fails with a message saying so. Compared below; not adopted.
- **Embedded text: `{who} {action}, {where}`**, e.g. *"a person in a hooded sweatshirt and pants hits the
  glass door or window repeatedly with a handheld tool or object, in front of the building entrance"*.
  Objects, scene, phase and anomaly are columns only.
- **Query instruction applied exactly once, by our code.** bge-large:
  `"Represent this sentence for searching relevant passages: "`. Qwen3-Embedding: **none** (the best of
  four tried; the CCTV-specific instruction first configured here was the worst).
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
0.578 / 0.312 (Qwen), within 0.008 of the targets. With the reranker (0015), the default becomes 74.9% /
49.1% (Gemini) and 63.3% / 31.2% (Qwen).

### Model, text and instruction comparison (2026-12-18)

Search r@5, gated, collapse off, in-memory exact search (checked equal to the database's flat search);
difference from bge-large + `{who} {action}, {where}` with 95% paired bootstrap:

| Variant | Gemini one video / all | Qwen one video / all |
|---|---|---|
| **bge-large, `{who} {action}, {where}`** | **69.5% / 42.5%** | **61.7% / 32.0%** |
| bge-large, + scene | 68.3% / 41.9% (both ties) | 61.7% / 36.7% (both ties) |
| bge-large, + objects + scene | 66.5% / 43.7% (both ties) | 63.3% / 38.3% (both ties) |
| bge-large, action only | 62.3% / 32.9% (**−7.2 / −9.6**) | 50.8% / 25.0% (**−10.9 / −7.0**) |
| Qwen3-Embedding, no instruction | 65.3% / 41.9% (ties) | 61.7% / 31.2% (ties) |
| Qwen3-Embedding, CCTV instruction | 63.5% / 37.1% (ties) | 61.7% / 31.2% (ties) |
| Qwen3-Embedding, + scene | 62.9% / 37.1% (**−6.6** / tie) | 57.8% / 29.7% (ties) |

- **Qwen3-Embedding is never ahead of bge-large** (all ties, with any of 4 query instructions). Served by
  vLLM (`--runner pooling`) for the test.
- **Adding the scene doesn't help** and lowers recall@1 within one video (Gemini 33.5% → 27.5%): every
  event in a video then shares the scene sentence. It helps Qwen's generic captions across videos a little
  (+4.7 to +6.2, ties). The scene stays a column, for filters and the agent's context.
- **`who` and `where` matter:** action only costs 7–11 points.

## Alternatives considered

- **`bge-small` (the old config):** smaller and faster, but not measured here; bge-large was chosen in
  the earlier dev experiments.
- **Embedding the scene (and objects) too:** tested, ties (table above); not adopted.
- **Qwen3-Embedding-0.6B:** tested, ties or worse; not adopted. With the reranker on top, both first
  stages end up close (0015).
- **Joined text of a whole window:** see 0014. It scores 5–8 points higher within one video, but it ranks
  windows (an easier task), and the agent needs events.

## Consequences

- Similarities are compressed: an unrelated caption (a dog in the snow) still scores 0.316 against a
  car break-in query. Only the ranking means anything, never an absolute threshold across queries.
- The grouping threshold (0.9) belongs to bge-large. Qwen3-Embedding has no threshold yet, and grouping
  refuses to run for it.
- Generic captions are the main failure (0014). That's a captioning and text problem more than a model
  problem.
