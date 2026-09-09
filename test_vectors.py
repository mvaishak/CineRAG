from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from eval_queries import EVAL_QUERIES

model = SentenceTransformer('all-MiniLM-L6-v2')
qdrant_client = QdrantClient(url="http://localhost:6333")

def diagnose_vector_quality(query: str, top_k: int = 20):
    vector = model.encode(query).tolist()
    results = qdrant_client.query_points(
        collection_name="movies", query=vector, limit=top_k
    ).points
    print(f"\n{query}")
    for r in results:
        print(f"  {r.score:.4f}  {r.payload['title']}")
    scores = [r.score for r in results]
    gap_top2 = scores[0] - scores[1] if len(scores) > 1 else None
    print(f"  Top score: {scores[0]:.4f} | Gap to #2: {gap_top2:.4f}")

if __name__ == "__main__":
    for query in EVAL_QUERIES:
        diagnose_vector_quality(query, top_k=20)
