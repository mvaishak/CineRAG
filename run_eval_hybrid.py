import json
from eval_queries import EVAL_QUERIES
from hybrid_search import hybrid_search
from generate import generate_answer

def run_eval(bm25_weight: float = 0.4, min_bm25_score: float = 2.0, top_k: int = 5):
    results = []
    for query in EVAL_QUERIES:
        retrieved = hybrid_search(
            query, top_k=top_k, bm25_weight=bm25_weight, min_bm25_score=min_bm25_score
        )

        if not retrieved:
            print(f"\n{query}\n  -> NO RESULTS")
            results.append({
                "query": query,
                "retrieved_titles": [],
                "answer": None,
            })
            continue

        movies = [payload for payload, score in retrieved]
        answer = generate_answer(query, movies)

        titles = [m["title"] for m in movies]
        results.append({
            "query": query,
            "retrieved_titles": titles,
            "answer": answer,
        })
        print(f"\n{query}\n  retrieved -> {titles}\n  answer -> {answer}\n")

    with open("eval_results_hybrid.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} results to eval_results_hybrid.json")

if __name__ == "__main__":
    run_eval()