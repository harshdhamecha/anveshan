# Embeddings and cosine similarity

An **embedding model** turns a piece of text into a list of numbers (a **vector**) so that texts with
similar meaning get vectors that point in similar directions. Search then becomes geometry: embed the
question, and return the captions whose vectors point most nearly the same way.

- Code: `src/anveshan/index/embed.py` (models, instruction, normalising, cache)
- Decision: `docs/decisions/0012-embedding-model-and-text.md`
- Dev numbers: `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`

## What gets embedded

Each caption event becomes one text, `{who} {action}, {where}`:

> *a person in a hooded sweatshirt and pants hits the glass door or window repeatedly with a handheld tool
> or object, in front of the building entrance*

`bge-large-en-v1.5` maps it to **1,024 numbers**. Objects, scene, phase and anomaly are stored as columns,
not embedded: adding the scene ("a residential living room…") would make every event in one video look
alike.

## Cosine similarity

```
cos(a, b) = (a · b) / (|a| |b|)        # from -1 to 1; 1 = same direction
```

We **normalise every vector to length 1** when it is made, so `|a| = |b| = 1` and cosine is just the dot
product. That's why the database can use inner product (`<#>`) for IVF and cosine distance (`<=>`, which
is `1 − cos`) for HNSW and still rank identically.

**Real examples** (query: *"A man in a black hoodie breaks the glass of a car window"*):

| Caption | Cosine |
|---|---|
| hooded person hits the glass door with a tool (Burglary079) | **0.636** |
| a small dog runs across the snowy yard (Abuse037) | 0.316 |
| a man in a white shirt and a man in a red shirt walk up behind a man (Stealing091) | 0.243 |
| two repeats of one action in neighbouring windows ("woman in a purple sari browses…") | 0.955 |

Note the dog: **0.316 for something completely unrelated.** bge's similarities live in a compressed band,
so only the *ranking* within one query means anything. A fixed cut-off like "only show results above
0.5" would behave differently for every query.

## Query instruction (asymmetric search)

BGE was trained with a prefix on the *question* side:
`"Represent this sentence for searching relevant passages: "`. The question ("a man breaks a window") and
the answer (a long caption) are different kinds of text, and the prefix tells the model which side it is
embedding. Documents get no prefix.

- On the example above, the prefix lowers every score a little (0.670 → 0.636, 0.341 → 0.316) but keeps
  the order.
- **Apply it exactly once.** fastembed's `query_embed` adds nothing for this model (we checked the
  installed source), so our code adds it. A test checks the model receives one prefix on queries and none
  on documents. Applying it twice, or forgetting it on one side, quietly shifts every score.

## Never compare vectors from different models

`bge-large` and `Qwen3-Embedding-0.6B` both output 1,024 numbers, but their spaces are unrelated: the
same axis means different things. A query vector carries its model (`QueryVector.model_id`), every SQL
query filters on it, and the approximate indexes are per model.

## Dev numbers (gated, flat, collapse on, group rule)

| Captions | Search r@5, one video | Search r@5, all videos | Random, one video / all |
|---|---|---|---|
| Gemini | 70.1% | 42.5% | 24.6% / 0.6% |
| Qwen x2-v2 | 62.5% | 32.0% | 22.8% / 0.6% |

Most misses are **generic captions**: "Vehicle driving" ties with every car caption in the video, and
"a dark car drives away" matches cars in other videos better than the right one.

## Interview questions

1. **Why normalise embeddings, and what does it buy you?**
   Cosine becomes a dot product, so inner-product and cosine indexes rank the same way, and scores are
   comparable across documents. You must still never compare across models.
2. **A user asks "show results above similarity 0.6". What's wrong with that?**
   Similarities are compressed and query-dependent (an unrelated caption scored 0.316 here). Use top-k, or
   calibrate per query, rather than one absolute threshold.
3. **What is a query instruction, and how can it silently break retrieval?**
   A prefix telling an asymmetric model it is embedding a question. Applied twice, or on documents, or
   forgotten on queries, it shifts every score without any error. Test the exact text the model receives.
