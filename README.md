# CineRAG

Semantic search over movies using TMDb data, sentence-transformer embeddings, and Qdrant.

## What it does
Given a natural language query ("mind-bending sci-fi about dreams"), returns
the most semantically relevant movies from a corpus of ~300 popular titles.

## Architecture
TMDb API -> enrichment (cast/crew) -> sentence-transformers embedding
-> Qdrant vector store -> FastAPI query endpoint

## Design decisions
- Embedded title + overview + genre + top cast + director as one combined
  document, to catch queries that reference cast/genre, not just plot.
- Used all-MiniLM-L6-v2 for speed during iteration; will benchmark against
  a larger model once eval set exists.
- [add observations from step 4 here]

## Known limitations (v1)
- No hybrid/keyword search yet — pure vector search misses exact title/actor matches
- No reranking
- No generation layer, returns raw candidates only

## Next steps
- Add BM25 hybrid search
- Add metadata filtering (genre, year, rating)
- Add reranking
- Add LLM generation layer with citations