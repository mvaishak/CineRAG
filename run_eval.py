import json
from eval_queries import EVAL_QUERIES
from test_generate import retrieve
from generate import generate_answer

def run_eval():
    results = []
    for query in EVAL_QUERIES:
        movies = retrieve(query)
        answer = generate_answer(query, movies)
        results.append({
            "query": query,
            "retrieved_titles": [m["title"] for m in movies],
            "answer": answer,
        })
        print(f"\n{query}\n-> {[m['title'] for m in movies]}\n-> {answer}\n")

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    run_eval()
