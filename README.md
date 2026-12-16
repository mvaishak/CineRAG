# CineRAG

CineRAG is a movie search and question-answering API. Describe the kind of film you want, such as “a mind-bending sci-fi movie about dreams,” and it retrieves matching movies, writes an answer, and returns the source records alongside it.

The project explores a practical retrieval problem: plot descriptions benefit from semantic search, while titles, actors, and directors need keyword matching. It combines both approaches before asking a language model to answer from the retrieved movie details.

## How search works

The included `movies.json` snapshot contains 300 TMDb movie records. Each search document combines the title, overview, genres, cast, and director.

1. `all-MiniLM-L6-v2` embeds the query, and Qdrant retrieves 20 candidates.
2. BM25 ranks the same corpus by keyword overlap.
3. Weighted reciprocal rank fusion merges the rankings and returns the requested number of movies.
4. For `/ask`, GPT-4o-mini receives those records and writes an answer with instructions to stay within their details.

Hybrid search is the API default. Set `use_hybrid` to `false` to compare it with vector search alone. The fusion code discounts BM25 and ignores weak keyword matches; these settings came from manual inspection of the small evaluation set, so they may need revisiting for another corpus.

## Run locally

Use Python with the dependencies in `requirements.txt`, Docker for Qdrant, and an OpenAI API key for answer generation. The embedding model downloads on first use.

```bash
git clone https://github.com/mvaishak/CineRAG.git
cd CineRAG
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file containing `OPENAI_API_KEY=your_openai_api_key`. Add `TMDB_API_KEY=your_tmdb_api_key` only if you want to refresh the movie snapshot with `python fetch_data.py`.

Start Qdrant, then build both indexes from the same snapshot. `index_movies.py` recreates the `movies` collection, replacing any existing contents.

```bash
docker run --rm -p 127.0.0.1:6333:6333 qdrant/qdrant
```

In another terminal, with the virtual environment active:

```bash
python index_movies.py
python bm25_index.py
uvicorn main:app --reload
```

Run these commands from the repository root because the scripts load local files using relative paths. Rebuild both indexes after changing `movies.json`. The API loads the BM25 pickle at startup; regenerate that file locally rather than loading an untrusted pickle.

## Use the API

`POST /query` returns ranked movie records. `POST /ask` returns an answer and its sources. `GET /health` is a basic health endpoint. Open `http://localhost:8000/docs` for the request and response schemas.

```bash
curl http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"a mind-bending sci-fi movie about dreams","top_k":5,"use_hybrid":true}'
```

Scores rank the results within the chosen search mode. Hybrid fusion scores and vector similarity scores use different scales, so they should not be compared directly.

## Evaluation and current limits

`eval_queries.py` contains eight example queries. `eval_results.json` and `eval_results_hybrid.json` save retrieved titles and generated answers for vector and hybrid search. The vector file has 11 queries, including three extra title/actor checks; the hybrid file has the eight shared queries. These are inspection examples, not a held-out accuracy benchmark or proof that hybrid search always wins.

To generate new outputs with Qdrant indexed and an OpenAI key configured:

```bash
python run_eval.py
python run_eval_hybrid.py
```

These scripts make model calls and overwrite their result files. The hybrid evaluation script uses a BM25 minimum score of `2.0`; the API defaults to `1.0`, so the saved comparison does not use identical settings to the default API.

The corpus is small and comes from popular movie listings. There is no reranker or explicit genre, year, rating, or runtime filtering. A request like “something like Interstellar but shorter” cannot enforce the runtime constraint. Generated answers can still infer details absent from the source overview, and a plausible answer can hide weak retrieval. The `test_*.py` files are manual diagnostic scripts that need local services or model access, rather than an isolated unit test suite.

## Main files

| File | Purpose |
| --- | --- |
| `fetch_data.py` | Fetch and enrich TMDb movie records |
| `index_movies.py` | Embed movies and populate Qdrant |
| `bm25_index.py` | Build the keyword index |
| `hybrid_search.py` | Retrieve candidates and fuse rankings |
| `generate.py` | Build the grounded answer prompt and call the model |
| `main.py` | Serve the FastAPI endpoints |
