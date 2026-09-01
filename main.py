from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from generate import generate_answer

app = FastAPI(title="Movie RAG API", description="API for querying movie embeddings", version="1.0.0")
model = SentenceTransformer('all-MiniLM-L6-v2')
client = QdrantClient(url="http://localhost:6333")

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class AskRequest(BaseModel):
    query: str
    top_k: int = 5

class MovieResult(BaseModel):
    title: str
    overview: str
    director: str | None = None
    genres: list[str]
    release_date: str
    score: float

class AskResponse(BaseModel):
    answer: str
    sources: list[MovieResult]

def retrieve_movies(query: str, top_k: int = 5):
    vector = model.encode(query).tolist()
    results = client.query_points(
        collection_name="movies",
        query=vector,
        limit=top_k,
    ).points
    return results

def to_movie_result(payload: dict, score: float) -> MovieResult:
    return MovieResult(
        title=payload['title'],
        overview=payload['overview'],
        director=payload.get('director'),
        genres=payload['genres'],
        release_date=payload['release_date'],
        score=score,
    )

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=list[MovieResult])
def query_movies(request: QueryRequest):
    search_result = retrieve_movies(request.query, request.top_k)
    return [to_movie_result(r.payload, r.score) for r in search_result] # pyright: ignore[reportArgumentType]


@app.post("/ask", response_model=AskResponse)
def ask_movies(request: AskRequest):
    results = retrieve_movies(request.query, request.top_k)

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No movies found matching that query. Try rephrasing or broadening it."
        )

    movies = [r.payload for r in results]
    answer = generate_answer(request.query, movies)
    sources = [to_movie_result(r.payload, r.score) for r in results] # pyright: ignore[reportArgumentType]

    return AskResponse(answer=answer, sources=sources) # pyright: ignore[reportArgumentType]