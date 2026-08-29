# This is what I'll use to fetch data from the TMDB API

import requests
import json
import os
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"

def fetch_movies(pages=10):
    movies = []
    for page in range(1, pages + 1):
        response = requests.get(f'{BASE_URL}/movie/popular', params={'api_key': API_KEY, 'page': page})
        response.raise_for_status() 
        movies.extend(response.json().get('results', [])) # (Alternatively I can use a for loop to append each movie, but this is more efficient apparently)
    return movies

def fetch_movie_details(movie_id):
    response = requests.get(f'{BASE_URL}/movie/{movie_id}', params={'api_key': API_KEY, 'append_to_response': 'credits'})
    response.raise_for_status()
    data = response.json()
    cast = [c["name"] for c in data.get("credits", {}).get("cast", [])[:7]]
    director = next((c["name"] for c in data.get("credits", {}).get("crew", [])
         if c["job"] == "Director"), None
    )
    return {
        "id": data["id"],
        "title": data["title"],
        "overview": data["overview"],
        "genres": [g["name"] for g in data["genres"]],
        "release_date": data.get("release_date", ""),
        "vote_average": data.get("vote_average", 0),
        "cast": cast,
        "director": director,
    }

if __name__ == "__main__":
    print("Fetching popular movies from TMDB...")
    raw_movies = fetch_movies(pages=15)
    print(f"Fetched {len(raw_movies)} movies. Fetching details for each movie...")
    enriched_movies = []
    for i,m in enumerate(raw_movies):
        try:
            enriched_movies.append(fetch_movie_details(m["id"]))
        except Exception as e:
            print(f"Skipped {m.get('title')}: {e}")
        if i % 25 == 0:
            print(f"  {i}/{len(raw_movies)}")
    with open("movies.json", "w") as f:
        json.dump(enriched_movies, f, indent=2)
    print(f"Done! Saved {len(enriched_movies)} to movies.json")