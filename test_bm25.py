import pickle
from bm25_index import tokenize
from test_generate import retrieve  # your existing vector search

with open("bm25_index.pkl", "rb") as f:
    data = pickle.load(f)
    bm25 = data["bm25"]
    movies = data["movies"]

def bm25_search(query: str, top_k: int = 5):
    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)
    ranked = sorted(zip(movies, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]

def compare(query: str):
    print(f"\nQUERY: {query}")
    print("Vector search:", [m["title"] for m in retrieve(query, top_k=5)])
    bm25_results = bm25_search(query, top_k=5)
    print("BM25 search:  ", [m["title"] for m, score in bm25_results])


if __name__ == "__main__":
    compare("Inception")                          # exact title — BM25 should win clean
    compare("a mind-bending sci-fi movie about dreams")  # semantic — vector should win
    compare("underdog sports story")               # semantic, but check for surprises