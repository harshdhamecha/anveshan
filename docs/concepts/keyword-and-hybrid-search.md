# Keyword and hybrid search (and why ours isn't BM25)

Vector search matches meaning; **keyword search** matches words. **Hybrid search** combines the two
rankings. On dev, neither keyword nor hybrid beat plain embeddings, and the reason is instructive.

- Code: `src/anveshan/index/search.py` (`keyword_sql`, `search_keyword`, `rrf`, `search_hybrid`)
- Results: `runs/index/eval/dev/20261218-095439_08e63bd/summary.md`

## Postgres full-text search

Each event stores `tsv = to_tsvector('english', text)`: words lower-cased, stemmed and stripped of stop
words ("breaks" → `break`, "hoodie" → `hoodi`; "a", "the", "of" dropped), indexed with GIN.

A query is turned into a `tsquery`. `plainto_tsquery` joins words with **AND**, which for a full sentence
matches almost nothing, so we swap `&` for `|` (match **any** word):

```
"A man in a black hoodie breaks the glass of a car window"
→ 'man' | 'black' | 'hoodi' | 'break' | 'glass' | 'car' | 'window'
```

Matches are ranked by **`ts_rank_cd`**: how often the query words appear and how close together.

## Why this is not BM25

BM25 weights each word by its **IDF** (inverse document frequency): a word found in few documents
("glass") counts far more than one found everywhere ("man"). `ts_rank_cd` has **no IDF** and no length
normalisation by default. On the query above the top keyword hit was:

> *"a **man** in a white shirt and a **man** in a red shirt walk up behind the **man** in the grey polo
> shirt"*: score 0.40

Three "man"s beat a caption about a hooded person breaking glass. BM25 would need an extension (e.g.
ParadeDB) or a separate engine; Stage 4 compared with Postgres's built-in ranking only.

## Hybrid: reciprocal-rank fusion (RRF)

Scores from different methods aren't comparable (a cosine of 0.6 vs a `ts_rank_cd` of 0.3), so RRF
uses **ranks** only:

```
score(d) = Σ over rankings of 1 / (k + rank(d)),  k = 60
```

Example: caption *b* is 1st in one list and 2nd in another → 1/61 + 1/62 = 0.0325; caption *a* is 1st in
only one list → 1/61 = 0.0164. Fusion rewards appearing fairly high in **both** lists. We fuse the top
100 of each.

## Dev numbers (gated, search r@5, group rule, difference from embeddings with 95% interval)

| Captions | Scope | Embeddings | Keyword | Hybrid |
|---|---|---|---|---|
| Gemini | one video | 70.1% | 52.1% (−18.0 [−26.3, −9.5]) | 65.3% (−4.8 [−9.5, −0.5]) |
| Gemini | all videos | 42.5% | 13.8% (−28.7) | 32.9% (−9.6) |
| Qwen | one video | 62.5% | 46.1% (−16.4) | 57.0% (−5.5, tie) |
| Qwen | all videos | 32.0% | 13.3% (−18.8) | 24.2% (−7.8) |

Hybrid is worse than embeddings alone because RRF gives the weak keyword ranking an equal vote. UCA
sentences and captions describe the same thing in different words ("fought" vs "wrestle across the
counter"), which is exactly where exact words fail.

## Interview questions

1. **What does IDF add to keyword ranking, and what goes wrong without it?**
   It down-weights common words. Without it, "man" or "car" repeated three times outranks the one
   distinctive word ("glass"), as on dev.
2. **Why use reciprocal-rank fusion instead of adding scores?**
   Scores from BM25, `ts_rank` and cosine are on different scales and distributions; ranks are
   comparable. RRF also needs no tuning beyond k.
3. **Hybrid search is usually recommended. Why did it lose here, and when would it win?**
   The keyword side was weak (no IDF, paraphrased queries), and RRF weights both sides equally. It wins
   when queries contain rare exact tokens the embedding blurs: plate numbers, names, product codes.
