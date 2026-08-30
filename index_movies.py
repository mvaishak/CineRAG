import json
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "movies"

def build_document_text(movie): #Combined text to be embedded for each movie
    parts = [
        movie["title"],
        movie["overview"],
        f"Genres: {', '.join(movie['genres'])}",
        f"Director: {movie['director']}" if movie.get("director") else "",
        f"Cast: {', '.join(movie['cast'])}" if movie.get('cast') else ""
    ]
    return "|".join(p for p in parts if p)

def main():
    with open("movies.json", "r") as f:
        movies = json.load(f)

    print(f"Loaded {len(movies)} movies from movies.json")
    print("Loading sentence transformer model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Building texts for each movie...")
    texts = [build_document_text(m) for m in movies]

    print(f"Generating embeddings for {len(texts)} docs...")
    embeddings = model.encode(texts, show_progress_bar=True)

    client = QdrantClient(url="http://localhost:6333")

    client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE)
    )

    points = [
        PointStruct(id=movie["id"], vector=embedding.tolist(), payload=movie) for movie, embedding in zip(movies, embeddings)
    ]
    print(f"Uploading {len(points)} points to Qdrant...")
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

if __name__ == "__main__":
    main()