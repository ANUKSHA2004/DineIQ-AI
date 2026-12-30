import json
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from functools import lru_cache


BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "structured_restaurant_data.json"


class RestaurantRAG:

    def __init__(self):

        print("Loading restaurant database...")

        with open(DATA_PATH, encoding="utf-8") as f:
            self.restaurants = json.load(f)

        if not self.restaurants:
            raise ValueError("Restaurant database is empty")

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"
        )

        self.documents = [
            self.create_document(r)
            for r in self.restaurants
        ]

        print("Generating embeddings...")

        embeddings = self.model.encode(
            self.documents,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        self.index = faiss.IndexFlatIP(
            embeddings.shape[1]
        )

        self.index.add(embeddings)

        print("FAISS indexed records:", self.index.ntotal)
        print("RAG Engine Ready!")


    def create_document(self, restaurant):

        return f"""
        Name: {restaurant.get('name', '')}
        Location: {restaurant.get('location', '')}
        Cuisine: {restaurant.get('food_style', '')}
        Type: {restaurant.get('type', '')}
        Rating: {restaurant.get('rating', '')}
        Price range: {restaurant.get('price_range', '')}
        Signature dishes: {restaurant.get('signatures', [])}
        Atmosphere: {restaurant.get('vibe', '')}
        Environment: {restaurant.get('environment', '')}
        Shortcomings: {restaurant.get('shortcomings', [])}
        """


    def search(self, query, top_k=5, min_rating=0):

        if not query.strip():
            return []

        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True
        )

        query_vector = np.asarray(
            query_vector,
            dtype=np.float32
        )

        scores, indices = self.index.search(
            query_vector,
            self.index.ntotal
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            restaurant = self.restaurants[int(idx)].copy()

            try:
                rating = float(restaurant.get("rating") or 0)
            except (ValueError, TypeError):
                rating = 0

            if rating < min_rating:
                continue

            restaurant["similarity"] = round(
                float(score), 4
            )

            results.append(restaurant)

            if len(results) >= int(top_k):
                break

        return results


@lru_cache(maxsize=1)
def get_rag_engine():
    return RestaurantRAG()


if __name__ == "__main__":

    engine = get_rag_engine()

    results = engine.search(
        "Japanese restaurant with ocean views",
        top_k=3
    )

    for r in results:

        print("\nRestaurant:", r.get("name"))
        print("Location:", r.get("location"))
        print("Rating:", r.get("rating"))
        print("Similarity:", r.get("similarity"))