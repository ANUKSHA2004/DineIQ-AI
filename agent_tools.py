# ============================================================
# DINEIQ - AGENTIC AI
# Phase 5 - Intelligent Tool Layer
# ============================================================

import json
import re
import time
import logging

from pathlib import Path
from functools import lru_cache
from collections import Counter

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hybrid_engine import (
    get_hybrid_engine,
    safe_text,
    safe_number
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("DineIQ-AgentTools")


# ============================================================
# TEXT PROCESSING
# ============================================================

def normalize_text(value):

    return " ".join(
        re.findall(
            r"\w+",
            safe_text(value).lower()
        )
    )


def contains_phrase(text, phrase):

    text = normalize_text(text)

    phrase = normalize_text(phrase)

    if not phrase:
        return False

    return f" {phrase} " in f" {text} "


# ============================================================
# AGENT TOOL CLASS
# ============================================================

class DineIQTools:

    def __init__(self):

        logger.info("Initializing DineIQ tools")

        self.engine = get_hybrid_engine()

        self.restaurants = self.engine.restaurants

        self.recipes = self.load_recipes()

        self.recipe_vectorizer = None

        self.recipe_matrix = None

        self.prepare_recipe_index()

        logger.info(
            "Loaded %d restaurants and %d recipes",
            len(self.restaurants),
            len(self.recipes)
        )

    # ========================================================
    # DATA LOADING
    # ========================================================

    def load_recipes(self):

        paths = [
            DATA_DIR / "augmented_recipe_data.json",
            DATA_DIR / "augmented_food_recipe.json"
        ]

        for path in paths:

            if not path.exists():
                continue

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            if isinstance(data, dict):

                data = data.get(
                    "recipes",
                    data.get(
                        "data",
                        list(data.values())
                    )
                )

            if isinstance(data, list):

                recipes = [
                    item for item in data
                    if isinstance(item, dict)
                ]

                if recipes:
                    return recipes

        return []

    # ========================================================
    # RECIPE INDEX
    # ========================================================

    def prepare_recipe_index(self):

        if not self.recipes:
            return

        documents = [
            safe_text(recipe)
            for recipe in self.recipes
        ]

        self.recipe_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        try:

            self.recipe_matrix = (
                self.recipe_vectorizer.fit_transform(
                    documents
                )
            )

        except ValueError:

            logger.warning(
                "Recipe index could not be built"
            )

            self.recipe_matrix = None

    # ========================================================
    # TOOL 1 - CUISINE AND LOCATION FILTER
    # ========================================================

    def filter_restaurants(
        self,
        cuisine=None,
        location=None,
        min_rating=0,
        max_price=None,
        strict_rating=False
    ):

        eligible = []

        for index, record in enumerate(
            self.restaurants
        ):

            rating = safe_number(
                record.get("rating")
            )

            if strict_rating:

                if rating <= float(min_rating):
                    continue

            elif rating < float(min_rating):
                continue

            food_style = (
                record.get("food_style")
                or record.get("cuisine")
                or ""
            )

            if cuisine and cuisine != "All":

                if not contains_phrase(
                    food_style,
                    cuisine
                ):
                    continue

            if location and location != "All":

                if not contains_phrase(
                    record.get("location"),
                    location
                ):
                    continue

            if max_price is not None:

                price = record.get("price_range")

                if (
                    isinstance(price, str)
                    and re.fullmatch(
                        r"\${1,5}",
                        price.strip()
                    )
                ):

                    price = len(price.strip())

                price = safe_number(
                    price,
                    default=-1
                )

                if (
                    price < 1
                    or price > 5
                    or not price.is_integer()
                    or price > float(max_price)
                ):
                    continue

            eligible.append(index)

        return eligible

    # ========================================================
    # TOOL 2 - HYBRID RESTAURANT SEARCH
    # ========================================================

    def search_restaurants(
        self,
        query,
        cuisine=None,
        location=None,
        min_rating=0,
        max_price=None,
        top_k=5,
        use_reranker=True,
        strict_rating=False
    ):

        start = time.perf_counter()

        query = str(query or "").strip()

        if not query:

            return {
                "status": "Empty query",
                "restaurants": []
            }

        top_k = max(
            1,
            min(int(top_k), 20)
        )

        eligible = self.filter_restaurants(
            cuisine=cuisine,
            location=location,
            min_rating=min_rating,
            max_price=max_price,
            strict_rating=strict_rating
        )

        if not eligible:

            return {
                "status": "No matching restaurants",
                "restaurants": [],
                "eligible_count": 0,
                "message": (
                    "No records satisfy all constraints."
                )
            }

        candidate_limit = max(
            30,
            top_k * 3
        )

        keyword_results = (
            self.engine.keyword_search(
                query,
                eligible,
                limit=candidate_limit
            )
        )

        semantic_results = (
            self.engine.semantic_search(
                query,
                eligible,
                limit=candidate_limit
            )
        )

        fused_results = (
            self.engine.reciprocal_rank_fusion(
                keyword_results,
                semantic_results
            )
        )

        bm25_scores = dict(keyword_results)

        semantic_scores = dict(
            semantic_results
        )

        fusion_scores = dict(
            fused_results
        )

        reranker_scores = {}

        ranked_results = fused_results

        reranker_status = "Disabled"

        if use_reranker and fused_results:

            try:

                ranked_results = (
                    self.engine.rerank(
                        query,
                        fused_results[
                            :max(15, top_k)
                        ]
                    )
                )

                reranker_scores = dict(
                    ranked_results
                )

                reranker_status = "Active"

            except Exception as error:

                logger.warning(
                    "Using RRF fallback: %s",
                    error
                )

                reranker_status = "RRF fallback"

        restaurants = []

        for rank, (index, score) in enumerate(
            ranked_results[:top_k],
            start=1
        ):

            record = self.restaurants[index]

            restaurants.append({

                "rank": rank,

                "id": record.get(
                    "itemId",
                    index
                ),

                "name": record.get(
                    "name",
                    "N/A"
                ),

                "location": record.get(
                    "location",
                    "N/A"
                ),

                "cuisine": (
                    record.get("food_style")
                    or record.get("cuisine")
                    or "N/A"
                ),

                "rating": safe_number(
                    record.get("rating")
                ),

                "price_range": record.get(
                    "price_range"
                ),

                "signature_dishes": (
                    record.get("signatures")
                    or record.get("signature_dishes")
                    or []
                ),

                "atmosphere": (
                    record.get("vibe")
                    or record.get("environment")
                    or "N/A"
                ),

                "shortcomings": (
                    record.get("shortcomings")
                    or []
                ),

                "scores": {

                    "bm25": bm25_scores.get(
                        index
                    ),

                    "semantic": semantic_scores.get(
                        index
                    ),

                    "rrf": fusion_scores.get(
                        index
                    ),

                    "cross_encoder": (
                        reranker_scores.get(index)
                    )
                },

                "evidence": (
                    self.engine.explain_match(
                        query,
                        index
                    )
                )
            })

        return {

            "status": "Success",

            "eligible_count": len(eligible),

            "returned_count": len(restaurants),

            "reranker": reranker_status,

            "latency_seconds": round(
                time.perf_counter() - start,
                4
            ),

            "restaurants": restaurants
        }

    # ========================================================
    # TOOL 3 - RESTAURANT COMPARISON
    # ========================================================

    def compare_restaurants(self, restaurants):

        if not restaurants:

            return {
                "status": "No restaurants to compare"
            }

        comparison = []

        for record in restaurants:

            comparison.append({

                "ID": record.get("id"),

                "Restaurant": record.get("name"),

                "Cuisine": record.get("cuisine"),

                "Location": record.get("location"),

                "Rating": record.get("rating"),

                "Price Range": record.get(
                    "price_range"
                ),

                "Signature Dishes": safe_text(
                    record.get("signature_dishes")
                ) or "N/A",

                "Atmosphere": safe_text(
                    record.get("atmosphere")
                ) or "N/A",

                "Shortcomings": safe_text(
                    record.get("shortcomings")
                ) or "N/A"
            })

        highest_rated = max(
            restaurants,
            key=lambda record: safe_number(
                record.get("rating")
            )
        )

        return {

            "status": "Success",

            "comparison": comparison,

            "highest_rated": highest_rated["name"],

            "highest_rating": highest_rated["rating"],

            "total_compared": len(comparison)
        }

    # ========================================================
    # TOOL 4 - RECIPE RETRIEVAL
    # ========================================================

    def search_recipes(
        self,
        query,
        top_k=3
    ):

        if self.recipe_matrix is None:

            return {
                "status": "Recipe index unavailable",
                "recipes": []
            }

        query = str(query or "").strip()

        if not query:

            return {
                "status": "Empty query",
                "recipes": []
            }

        query_vector = (
            self.recipe_vectorizer.transform(
                [query]
            )
        )

        scores = cosine_similarity(
            query_vector,
            self.recipe_matrix
        )[0]

        ranked_indices = np.argsort(
            -scores
        )

        results = []

        for index in ranked_indices:

            if scores[index] <= 0:
                continue

            recipe = self.recipes[int(index)]

            title = (
                recipe.get("name")
                or recipe.get("title")
                or recipe.get("recipe_name")
                or recipe.get("RecipeName")
                or f"Recipe {int(index) + 1}"
            )

            results.append({

                "rank": len(results) + 1,

                "recipe_name": title,

                "similarity": round(
                    float(scores[index]),
                    4
                ),

                "source_index": int(index),

                "recipe": recipe
            })

            if len(results) >= int(top_k):
                break

        return {

            "status": (
                "Success"
                if results
                else "No matching recipes"
            ),

            "total_matches": len(results),

            "recipes": results
        }

    # ========================================================
    # TOOL 5 - ANALYTICS
    # ========================================================

    def analytics(
        self,
        cuisine=None,
        location=None,
        min_rating=0
    ):

        eligible = self.filter_restaurants(
            cuisine=cuisine,
            location=location,
            min_rating=min_rating
        )

        records = [
            self.restaurants[index]
            for index in eligible
        ]

        if not records:

            return {
                "status": "No matching data",
                "total_restaurants": 0
            }

        ratings = [
            safe_number(record.get("rating"))
            for record in records
            if 0 < safe_number(
                record.get("rating")
            ) <= 5
        ]

        cuisines = Counter(

            safe_text(
                record.get("food_style")
                or record.get("cuisine")
            )

            for record in records

            if (
                record.get("food_style")
                or record.get("cuisine")
            )
        )

        locations = Counter(

            safe_text(record.get("location"))

            for record in records

            if record.get("location")
        )

        top_restaurants = sorted(
            records,
            key=lambda record: safe_number(
                record.get("rating")
            ),
            reverse=True
        )[:5]

        return {

            "status": "Success",

            "total_restaurants": len(records),

            "unique_cuisines": len(cuisines),

            "unique_locations": len(locations),

            "average_rating": (
                round(float(np.mean(ratings)), 2)
                if ratings
                else None
            ),

            "highest_rating": (
                max(ratings)
                if ratings
                else None
            ),

            "lowest_rating": (
                min(ratings)
                if ratings
                else None
            ),

            "top_cuisines": dict(
                cuisines.most_common(10)
            ),

            "top_locations": dict(
                locations.most_common(10)
            ),

            "top_restaurants": [

                {
                    "name": record.get("name"),
                    "rating": record.get("rating"),
                    "location": record.get("location")
                }

                for record in top_restaurants
            ]
        }

    # ========================================================
    # TOOL 6 - EVIDENCE VALIDATION
    # ========================================================

    def validate_results(
        self,
        restaurants,
        cuisine=None,
        location=None,
        min_rating=0,
        max_price=None,
        strict_rating=False
    ):

        valid_indices = self.filter_restaurants(
            cuisine=cuisine,
            location=location,
            min_rating=min_rating,
            max_price=max_price,
            strict_rating=strict_rating
        )

        valid_ids = {

            self.restaurants[index].get(
                "itemId",
                index
            )

            for index in valid_indices
        }

        verified = []

        rejected = []

        for record in restaurants:

            if record.get("id") in valid_ids:

                verified.append(record)

            else:

                rejected.append(record)

        total = len(restaurants)

        return {

            "status": (
                "Validated"
                if total
                else "No results"
            ),

            "total_results": total,

            "verified_count": len(verified),

            "rejected_count": len(rejected),

            "constraint_compliance": (
                round(
                    len(verified) / total * 100,
                    2
                )
                if total
                else None
            ),

            "verified_restaurants": verified,

            "rejected_restaurants": rejected
        }


# ============================================================
# CACHED TOOL INSTANCE
# ============================================================

@lru_cache(maxsize=1)
def get_agent_tools():

    return DineIQTools()


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("DINEIQ - AGENT TOOL TESTING")
    print("=" * 65)

    tools = get_agent_tools()

    print("\nTEST 1 - RESTAURANT SEARCH")

    search = tools.search_restaurants(

        query=(
            "Japanese restaurant with peaceful "
            "atmosphere and authentic cuisine"
        ),

        cuisine="Japanese",

        min_rating=4.0,

        top_k=5
    )

    restaurants = search["restaurants"]

    for restaurant in restaurants:

        print(
            restaurant["name"],
            "|",
            restaurant["cuisine"],
            "|",
            restaurant["rating"]
        )

    assert restaurants, (
        "No Japanese restaurants retrieved"
    )

    assert all(
        contains_phrase(
            restaurant["cuisine"],
            "Japanese"
        )
        for restaurant in restaurants
    )

    assert all(
        restaurant["rating"] >= 4.0
        for restaurant in restaurants
    )

    print("\nTEST 2 - RESTAURANT COMPARISON")

    comparison = tools.compare_restaurants(
        restaurants
    )

    print(
        "Highest rated:",
        comparison["highest_rated"]
    )

    print(
        "Restaurants compared:",
        comparison["total_compared"]
    )

    print("\nTEST 3 - RECIPE RETRIEVAL")

    recipes = tools.search_recipes(
        "chicken rice",
        top_k=3
    )

    print(
        "Recipe matches:",
        len(recipes["recipes"])
    )

    for recipe in recipes["recipes"]:

        print(
            recipe["recipe_name"],
            "|",
            recipe["similarity"]
        )

    print("\nTEST 4 - DATABASE ANALYTICS")

    analytics = tools.analytics()

    print(
        json.dumps(
            analytics,
            indent=4,
            ensure_ascii=False,
            default=str
        )
    )

    print("\nTEST 5 - EVIDENCE VALIDATION")

    validation = tools.validate_results(
        restaurants,
        cuisine="Japanese",
        min_rating=4.0
    )

    print(
        "Verified:",
        validation["verified_count"]
    )

    print(
        "Rejected:",
        validation["rejected_count"]
    )

    print(
        "Constraint compliance:",
        validation["constraint_compliance"],
        "%"
    )

    assert validation["rejected_count"] == 0

    print("\nTEST 6 - INVALID CONSTRAINT")

    impossible = tools.search_restaurants(
        query="Japanese food",
        cuisine="NON_EXISTENT_CUISINE_XYZ",
        top_k=5
    )

    assert not impossible["restaurants"]

    print("Invalid constraint handled correctly")

    print("\n" + "=" * 65)
    print("AGENT TOOL TESTS COMPLETED")
    print("=" * 65)