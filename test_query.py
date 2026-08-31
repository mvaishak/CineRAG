from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
client = QdrantClient(url="http://localhost:6333")

def search(query, top_k=5):
    query_embedding = model.encode(query).tolist()
    search_result = client.query_points(
        collection_name="movies",
        query=query_embedding,
        limit=top_k
    ).points
    for r in search_result:
        print(f"{r.score:.3f}  {r.payload['title']} ({r.payload['release_date'][:4]})") # type: ignore

if __name__ == "__main__":
    search("a mind-bending sci-fi movie about dreams")
    print("\n")
    search("underdog sports story")
