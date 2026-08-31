import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MODEL = "gpt-4o-mini"

def build_prompt(query, retrieved_movies):
    context_blocks = []
    for movie in retrieved_movies:
        context_blocks.append(f"Title: {movie['title']}\nOverview: {movie['overview']}\nDirector: {movie.get('director', 'N/A')}\nGenres: {', '.join(movie['genres'])}\nRelease Date: {movie['release_date']}\n")
    context = "\n\n".join(context_blocks)
    prompt = f"""You are a movie recommendation assistant. Answer the user's
question using ONLY the movies listed below. Do not mention or invent any
movie that isn't in this list. If none of these movies genuinely fit the
question, say so honestly instead of forcing a weak match.

MOVIES:
{context}

QUESTION: {query}

Give a direct answer (2-4 sentences), naming which movie(s) fit best and why,
referencing specific plot or genre details from the descriptions above."""
    return prompt

def generate_answer(query, retrieved_movies):
    prompt = build_prompt(query, retrieved_movies)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=300
    )
    return response.choices[0].message.content
