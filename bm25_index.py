import json
import pickle
from rank_bm25 import BM25Okapi

STOPWORDS = {
    "a", "an", "the", "is", "of", "in", "on", "at", "to", "and", "or",
    "with", "about", "for", "movie", "film",  # domain-specific stopwords too —
    # "movie" and "film" appear in almost every query and many overviews,
    # contributing noise the same way "a" does
}

def tokenize(text: str) -> list[str]:
    tokens = text.lower().split()
    return [t for t in tokens if t not in STOPWORDS]

def build_doc_text(movie):
    parts = [
        movie["title"],
        movie["overview"],
        " ".join(movie["genres"]),
        movie.get("director") or "",
        " ".join(movie.get("cast", [])),
    ]
    return " ".join(p for p in parts if p)

def build_bm25_index():
    with open('movies.json', 'r') as f:
        movies = json.load(f)

    corpus = [build_doc_text(movie) for movie in movies]
    tokenized_corpus = [tokenize(doc) for doc in corpus]
    bm25 = BM25Okapi(tokenized_corpus)

    with open('bm25_index.pkl', 'wb') as f:
        pickle.dump({"bm25":bm25, "movies":movies}, f)

    print(f"BM25 index built and saved to bm25_index.pkl with {len(movies)} movies.")

if __name__ == "__main__":
    build_bm25_index()
