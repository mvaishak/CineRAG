from hybrid_search import hybrid_search
from eval_queries import EVAL_QUERIES

def run(bm25_weight: float = 0.4, min_bm25_score: float = 2.0):
    print(f"--- bm25_weight={bm25_weight}, min_bm25_score={min_bm25_score} ---")
    for query in EVAL_QUERIES:
        results = hybrid_search(query, top_k=5, bm25_weight=bm25_weight, min_bm25_score=min_bm25_score)
        titles = [payload["title"] for payload, score in results]
        print(f"{query}\n  -> {titles}\n")

if __name__ == "__main__":
    EVAL_QUERIES += [
    "Inception",
    "a movie starring Tom Hanks",
    "12 Angry Men",
    ]
    run()  # default weighted+thresholded fusion
    # run(bm25_weight=0.0)  # uncomment to compare against pure vector search