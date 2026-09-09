import pickle
from bm25_index import tokenize
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
qdrant_client = QdrantClient(url="http://localhost:6333")

with open("bm25_index.pkl", "rb") as f:
    _bm25_data = pickle.load(f)
    bm25 = _bm25_data["bm25"]
    bm25_movies = _bm25_data["movies"]


def vector_search(query: str, top_k: int = 20):
    """Wider net than final top_k — need enough candidates from each
    method for fusion to have material to work with."""
    vector = model.encode(query).tolist()
    results = qdrant_client.query_points(
        collection_name="movies", query=vector, limit=top_k
    ).points
    return [(r.payload["id"], r.payload) for r in results]


def bm25_search(query: str, top_k: int = 20):
    """Returns results AND raw scores separately, so fusion can filter
    out weak/noise matches instead of trusting every top-k slot blindly."""
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)
    ranked = sorted(zip(bm25_movies, scores), key=lambda x: x[1], reverse=True)
    top = ranked[:top_k]
    results = [(m["id"], m) for m, score in top]
    raw_scores = [score for m, score in top]
    return results, raw_scores


def reciprocal_rank_fusion(
    vector_results,
    bm25_results,
    bm25_raw_scores,
    k: int = 60,
    bm25_weight: float = 0.4,
    min_bm25_score: float = 1.0,
):
    """
    RRF score for a doc = sum over each ranking of 1 / (k + rank).

    bm25_weight < 1.0 discounts BM25's contribution relative to vector
    search. This matters because BM25 "hits" on a mostly-semantic query
    (no strong keyword overlap) are often noise, not genuine relevance,
    and equal weighting let that noise outrank confidently-ranked vector
    results (e.g. "12 Angry Men" for "a courtroom drama" was pushed out
    entirely before this fix — see eval notes).

    min_bm25_score filters out BM25 matches too weak to represent a real
    keyword match at all — a near-zero score means the query terms barely
    appear in the document, and shouldn't earn a fusion boost just for
    occupying a top-20 slot by default.

    NOTE: both bm25_weight and min_bm25_score were set based on manual
    inspection of raw BM25 scores across the eval set, not a calibrated
    search. Revisit if the corpus grows or query patterns shift.
    """
    scores: dict[int, float] = {}
    payloads: dict[int, dict] = {}

    for rank, (doc_id, payload) in enumerate(vector_results):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)
        payloads[doc_id] = payload

    for rank, ((doc_id, payload), raw_score) in enumerate(zip(bm25_results, bm25_raw_scores)):
        if raw_score < min_bm25_score:
            continue  # too weak to count as a genuine keyword match
        scores[doc_id] = scores.get(doc_id, 0) + bm25_weight * (1 / (k + rank + 1))
        payloads[doc_id] = payload

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(payloads[doc_id], score) for doc_id, score in fused]


def hybrid_search(query: str, top_k: int = 5, bm25_weight: float = 0.4, min_bm25_score: float = 1.0):
    vec_results = vector_search(query, top_k=20)
    bm25_results, bm25_raw_scores = bm25_search(query, top_k=20)
    fused = reciprocal_rank_fusion(
        vec_results, bm25_results, bm25_raw_scores,
        bm25_weight=bm25_weight, min_bm25_score=min_bm25_score,
    )
    return fused[:top_k]