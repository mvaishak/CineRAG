from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

app = FastAPI(title="Movie RAG API", description="API for querying movie embeddings", version="1.0.0")
model = SentenceTransformer('all-MiniLM-L6-v2')
client = QdrantClient(url="http://localhost:6333")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class MovieResult(BaseModel):
    title: str
    overview: str
    director: str | None = None
    genres: list[str]
    release_date: str
    score: float

@app.post("/query", response_model=list[MovieResult])
def query_movies(request: QueryRequest):
    query_embedding = model.encode(request.query).tolist()
    search_result = client.query_points(
        collection_name="movies",
        query=query_embedding,
        limit=request.top_k
    ).points
    results = [
        MovieResult(
            title=r.payload['title'], # type: ignore
            overview=r.payload['overview'], # type: ignore
            director=r.payload.get('director'), # type: ignore
            genres=r.payload['genres'], # type: ignore
            release_date=r.payload['release_date'], # type: ignore
            score=r.score
        ) for r in search_result
    ]
    return results

@app.get("/health")
def health():
    return {"status": "ok"}