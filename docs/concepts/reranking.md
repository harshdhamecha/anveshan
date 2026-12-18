# Reranking: bi-encoders, cross-encoders and two-stage search

Search runs in two stages. A fast **bi-encoder** (bge-large) finds candidates; a slower, more careful
**cross-encoder** (Qwen3-Reranker-0.6B) rescores the best 20.

- Code: `src/anveshan/index/rerank.py`, `search(..., reranker=...)` in `src/anveshan/index/search.py`
- Decision: `docs/decisions/0015-reranking.md`
- Comparison of every setting: `runs/index/experiments/rerankers/dev/20261218-124443_e925b92/summary.md`

## Bi-encoder vs cross-encoder

| | Bi-encoder (embedding model) | Cross-encoder (reranker) |
|---|---|---|
| Input | one text at a time | the query and one caption together |
| Output | a vector per text | one relevance score per pair |
| Precompute captions? | yes, embed once, store | no, every (query, caption) pair is a new call |
| Speed | compare against thousands in ~3 ms | ~1 ms per pair on the GPU, so only the top N |
| Sees details across texts? | only through the two vectors | yes, every query word can attend to every caption word |
| Ours | bge-large, Qwen3-Embedding | Qwen3-Reranker-0.6B, bge-reranker-v2-m3 |

"Bi-encoder" is a way of using a model, not a model name. Both bge-large (a BERT-style encoder) and
Qwen3-Embedding (a decoder LLM) are used as bi-encoders here.

## How the stages fit

```
query ──bge-large──> vector ──cosine vs all captions──> top 20 raw events
                                                          │
                         Qwen3-Reranker reads (query, caption) for each of the 20
                                                          │
                     reorder by reranker score ──> collapse repeats ──> top 5
```

Collapsing after reranking matters: the reranker sees every repeat and the best one is kept.

## What the scores look like

Query *"A man in a black hoodie breaks the glass of a car window"*:

| Caption | Cosine (bi-encoder) | Reranker |
|---|---|---|
| a person in a black hoodie smashes the side window of a parked car with a rock | — | **0.996** |
| a hooded person hits the glass door with a tool | 0.636 | 0.095 |
| a small dog runs across the snowy yard | 0.316 | 0.00001 |

The bi-encoder's scores sit in a narrow band (an unrelated dog still gets 0.316). The reranker's
are spread out, and it notices that a glass *door* is not a *car window*.

Qwen3-Reranker is a small LLM asked "does this document meet the query? yes or no"; its score is P(yes).
It expects a specific prompt (system line, `<Instruct>`, `<Query>`, `<Document>`), which `rerank.py`
builds exactly once per side.

## Dev numbers (gated, group rule, after bge-large)

| Captions | Scope | No rerank r@5 | Qwen3-Reranker top 20 | Ceiling: first stage r@20 |
|---|---|---|---|---|
| Gemini | one video | 70.1% | **74.9%** | 94.6% |
| Gemini | all videos | 42.5% | **49.1%** (+6.6 [+2.2, +11.3]) | 68.3% |
| Qwen | one video | 62.5% | 63.3% | 91.4% |
| Qwen | all videos | 32.0% | 31.2% | 51.6% |

- **The ceiling:** a reranker of the top 20 can only reorder what the first stage found, so r@20 is the
  most it could reach. We get a quarter to a third of the way there on Gemini captions.
- **Why Qwen's captions don't gain:** a reranker can only use what the caption says. Qwen writes
  "a person in dark clothing walks on the sidewalk" in many windows; there's nothing to tell them apart.
- **bge-reranker-v2-m3** ties on r@5 but often ranks another video's caption first (r@1 across videos
  15.0% vs 21.6% on Gemini captions).
- **Top 20 beat top 50,** and the model's default instruction beat a CCTV-specific one.

## Practical notes

- **GPU memory:** the reranker needs ~2.2 GB. On the 16 GB card it doesn't fit beside `vl8b` as
  `serve.sh` runs it, because vLLM counts other processes' memory against its share (0015).
- **Not bit-reproducible:** the same pair scored in a different batch can move by up to ~0.1, which flips
  near-ties. Scores are cached in Postgres, so reruns are stable.

## Interview questions

1. **Why not use the cross-encoder for the whole search?**
   It needs one model call per (query, caption) pair and nothing can be precomputed. Scoring 1,000
   captions per query is 1,000 calls; the bi-encoder narrows it to 20 in milliseconds.
2. **How do you know how much a reranker could help before trying one?**
   Measure the first stage's recall@N for the N you would rerank. Here r@20 was 95% vs r@5 70% (Gemini, one
   video): up to 25 points were available.
3. **Your reranker helped one caption model and not the other. Why?**
   A reranker reads the caption text; if captions are generic, there's no detail to match. Better
   captions, not a better ranker, fix that.
