# CineRAG

Semantic search and grounded Q&A over movies using TMDb data,
sentence-transformer embeddings, Qdrant, and LLM-based generation.

## What it does
Given a natural language query ("mind-bending sci-fi about dreams"), returns
the most semantically relevant movies from a corpus of ~300 popular titles —
either as a raw ranked list, or as a direct natural-language answer grounded
in the retrieved movies' actual details.

## Architecture
TMDb API -> enrichment (cast/crew) -> sentence-transformers embedding
-> Qdrant vector store -> FastAPI retrieval endpoint -> GPT-4o-mini
generation (grounded on retrieved context) -> natural-language answer + sources

## Design decisions
- Embedded title + overview + genre + top cast + director as one combined
  document, to catch queries that reference cast/genre, not just plot.
- Used all-MiniLM-L6-v2 for speed during iteration; will benchmark against
  a larger model once retrieval quality needs closer scrutiny.
- Generation layer is deliberately permissive about picking the best
  candidate from a noisy top-k, rather than defaulting to result #1 —
  testing showed this reliably surfaces the genuine match even when
  retrieval includes irrelevant titles.
- Prompt explicitly restricts the model to stated overview content, to
  limit inferred or hallucinated plot claims, and instructs it to say so
  honestly when nothing in the retrieved set genuinely fits.

## Generation layer (v1)
- Retrieved context passed to GPT-4o-mini, instructed to only use provided
  movies and to admit when nothing fits well.
- Verified against an out-of-corpus query (no matching movie in the
  dataset) — model correctly declined to force a match instead of
  fabricating a title.
- Fixed baseline eval set of 8 queries (`eval_queries.py` / `eval_results.json`)
  for comparing future retrieval changes.

## Known limitations
- No hybrid/keyword search yet — pure vector search misses exact title/actor
  matches, and generation is currently masking this rather than it being
  fixed at the source (won't scale as a long-term strategy)
- No reranking
- Soft over-claiming on thin evidence: model can imply plot details (e.g. a
  "twist ending") that the source overview doesn't explicitly confirm, even
  when the movie itself is a reasonable match — hedged language present but
  not fully eliminated
- Ambiguous queries can return multiple valid picks by default — not yet an
  intentional design choice (single-answer vs. tie-allowed undecided)
- Corpus limited to ~300 popular/mainstream titles, skews recent and
  English-language

## Next steps
- Add BM25 hybrid search to reduce retrieval noise directly
- Add metadata filtering (genre, year, rating)
- Add reranking
- Tighten prompt to distinguish "explicitly stated" vs. "inferred" content
- Decide on single- vs. multi-answer behavior for ambiguous queries
- Re-run the 8-query eval set after hybrid search lands, diff results
  against this baseline

## API
- `POST /query` — raw retrieval, returns ranked movies only (debugging)
- `POST /ask` — full RAG: retrieval + grounded natural-language answer + sources