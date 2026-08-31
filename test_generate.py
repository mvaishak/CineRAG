from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from generate import generate_answer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(url="http://localhost:6333")

def retrieve(query, top_k=5):
    vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name="movies", query=vector, limit=top_k
    ).points
    return [r.payload for r in results]

def ask(query):
    movies = retrieve(query)
    print(f"\nQUERY: {query}")
    print("Retrieved:", [m["title"] for m in movies]) # type: ignore
    answer = generate_answer(query, movies)
    print(f"\nANSWER:\n{answer}\n")
    print("=" * 60)

if __name__ == "__main__":
    ask("a mind-bending sci-fi movie about dreams")
    ask("underdog sports story")
    ask("a movie about a talking raccoon detective")  # deliberately absurd — tests honesty
