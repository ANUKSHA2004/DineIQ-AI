# ============================================================
# DINEIQ - PERSONALIZATION ENGINE
# Phase 6 - Preference-Based Recommendation
# ============================================================

import re
import json
import math

from copy import deepcopy

from memory_engine import (
    ConversationMemory,
    parse_price,
    safe_rating,
    normalize_text
)


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_WEIGHTS = {

    "relevance": 0.35,

    "cuisine": 0.25,

    "location": 0.15,

    "budget": 0.15,

    "rating": 0.10
}


SUPPORTED_CUISINES = [

    "Japanese",
    "Indian",
    "Italian",
    "Mexican",
    "Chinese",
    "French",
    "Thai",
    "Korean",
    "American",
    "Persian",
    "Seafood",
    "Vietnamese",
    "Mediterranean",
    "Spanish",
    "Greek",
    "Californian",
    "Plant-Based",
    "South Indian",
    "North Indian",
    "New American"
]


# ============================================================
# PERSONALIZATION ENGINE
# ============================================================

class PersonalizationEngine:

    def __init__(
        self,
        memory=None,
        weights=None,
        restaurants=None
    ):

        self.memory = (
            memory
            if memory is not None
            else ConversationMemory()
        )

        self.weights = deepcopy(
            weights or DEFAULT_WEIGHTS
        )

        if set(self.weights) != set(DEFAULT_WEIGHTS):
            raise ValueError("Invalid weight keys")

        if any(
            not math.isfinite(value)
            or value < 0
            for value in self.weights.values()
        ):
            raise ValueError(
                "Weights must be finite and non-negative"
            )

        if self.weights["relevance"] <= 0:
            raise ValueError(
                "Relevance weight must be positive"
            )

        self.restaurants = restaurants or []

        self.cuisines = set(
            SUPPORTED_CUISINES
        )

        self.locations = set()

        for record in self.restaurants:

            cuisine = (
                record.get("food_style")
                or record.get("cuisine")
            )

            location = record.get("location")

            if isinstance(cuisine, str) and cuisine:

                self.cuisines.add(
                    cuisine.strip()
                )

            if isinstance(location, str) and location:

                self.locations.add(
                    location.strip()
                )

    # ========================================================
    # TEXT MATCHING
    # ========================================================

    def match_text(self, text, target):

        text = normalize_text(text)

        target = normalize_text(target)

        if not target:
            return False

        return (
            f" {target} "
            in f" {text} "
        )

    # ========================================================
    # EXPLICIT PREFERENCE DETECTION
    # ========================================================

    def extract_preferences(self, question):

        text = str(question or "").lower()

        preferences = {}

        preference_patterns = [

            "i prefer",
            "i like",
            "i love",
            "my favourite",
            "my favorite",
            "my preferred",
            "my budget",
            "my minimum rating",
            "remember that",
            "remember my",
            "i usually",
            "i always"
        ]

        if not any(
            pattern in text
            for pattern in preference_patterns
        ):

            return preferences

        # Avoid learning obvious negative preferences

        negative_patterns = [

            "i don't like",
            "i do not like",
            "i dislike",
            "i hate",
            "i don't prefer",
            "i do not prefer",
            "avoid",
            "not interested",
            "except"
        ]

        if any(
            pattern in text
            for pattern in negative_patterns
        ):

            return preferences

        # Cuisine detection

        for cuisine in sorted(
            self.cuisines,
            key=len,
            reverse=True
        ):

            if self.match_text(
                text,
                cuisine
            ):

                preferences["cuisine"] = cuisine

                break

        # Location detection

        for location in sorted(
            self.locations,
            key=len,
            reverse=True
        ):

            if self.match_text(
                text,
                location
            ):

                preferences["location"] = location

                break

        # Explicit price tier detection

        price_match = re.search(
            r"(?:price tier|budget tier|"
            r"price level|maximum price tier)"
            r"\s*(?:is|of|:)?\s*([1-5])\b",
            text
        )

        if price_match:

            preferences["max_price"] = int(
                price_match.group(1)
            )

        else:

            dollar_match = re.search(
                r"(?<!\$)\${1,5}(?![\d$])",
                text
            )

            if dollar_match:

                preferences["max_price"] = len(
                    dollar_match.group()
                )

        # Rating detection

        rating_match = re.search(
            r"(?:minimum rating|rated at least|"
            r"rating of at least|rating above)"
            r"\s*(?:is|of|:)?\s*"
            r"([0-5](?:\.\d+)?)",
            text
        )

        if rating_match:

            rating = safe_rating(
                rating_match.group(1)
            )

            if rating is not None:

                preferences["min_rating"] = rating

        return preferences

    # ========================================================
    # LEARN EXPLICIT USER PREFERENCES
    # ========================================================

    def learn_preferences(self, question):

        extracted = self.extract_preferences(
            question
        )

        if extracted:

            self.memory.update_preferences(
                **extracted
            )

        return {

            "updated": bool(extracted),

            "extracted": extracted,

            "current_preferences": (
                self.memory.get_preferences()
            )
        }

    # ========================================================
    # MANUAL PREFERENCE SETTINGS
    # ========================================================

    def set_preferences(
        self,
        cuisine=None,
        location=None,
        max_price=None,
        min_rating=None
    ):

        return self.memory.update_preferences(

            cuisine=cuisine,

            location=location,

            max_price=max_price,

            min_rating=min_rating
        )

    def get_preferences(self):

        return self.memory.get_preferences()

    def reset_preferences(self):

        return self.memory.clear_preferences()

    # ========================================================
    # RETRIEVAL RELEVANCE
    # ========================================================

    def relevance_score(
        self,
        rank,
        total_results
    ):

        if total_results <= 1:

            return 1.0

        return max(
            0.0,
            1.0 - (
                (rank - 1)
                / total_results
            )
        )

    # ========================================================
    # CUISINE MATCH
    # ========================================================

    def cuisine_score(
        self,
        restaurant,
        preference
    ):

        cuisine = (
            restaurant.get("cuisine")
            or restaurant.get("food_style")
            or ""
        )

        if self.match_text(
            cuisine,
            preference
        ):

            return 1.0

        return 0.0

    # ========================================================
    # LOCATION MATCH
    # ========================================================

    def location_score(
        self,
        restaurant,
        preference
    ):

        location = restaurant.get(
            "location",
            ""
        )

        if self.match_text(
            location,
            preference
        ):

            return 1.0

        return 0.0

    # ========================================================
    # BUDGET MATCH
    # ========================================================

    def budget_score(
        self,
        restaurant,
        max_price
    ):

        price = parse_price(
            restaurant.get("price_range")
        )

        if price is None:
            return 0.0

        if price <= max_price:
            return 1.0

        difference = price - max_price

        return max(
            0.0,
            1.0 - difference * 0.5
        )

    # ========================================================
    # RATING MATCH
    # ========================================================

    def rating_score(
        self,
        restaurant,
        minimum_rating
    ):

        rating = safe_rating(
            restaurant.get("rating")
        )

        if rating is None:
            return 0.0

        if rating >= minimum_rating:
            return 1.0

        return max(
            0.0,
            1.0 - (minimum_rating - rating)
        )

    # ========================================================
    # PERSONALIZATION SCORE
    # ========================================================

    def calculate_score(
        self,
        restaurant,
        rank,
        total_results,
        preferences=None
    ):

        if preferences is None:

            preferences = self.get_preferences()

        components = {}

        explanations = []

        components["relevance"] = (
            self.relevance_score(
                rank,
                total_results
            )
        )

        explanations.append(
            f"Original retrieval rank: {rank}"
        )

        # Cuisine preference

        if preferences.get("cuisine"):

            score = self.cuisine_score(

                restaurant,

                preferences["cuisine"]
            )

            components["cuisine"] = score

            if score == 1:

                explanations.append(
                    "Matches preferred cuisine"
                )

            else:

                explanations.append(
                    "Preferred cuisine not matched"
                )

        # Location preference

        if preferences.get("location"):

            score = self.location_score(

                restaurant,

                preferences["location"]
            )

            components["location"] = score

            if score == 1:

                explanations.append(
                    "Matches preferred location"
                )

            else:

                explanations.append(
                    "Outside preferred location"
                )

        # Budget preference

        if preferences.get("max_price") is not None:

            score = self.budget_score(

                restaurant,

                preferences["max_price"]
            )

            components["budget"] = score

            price = parse_price(
                restaurant.get("price_range")
            )

            if price is None:

                explanations.append(
                    "Price information unavailable"
                )

            elif score == 1:

                explanations.append(
                    "Within preferred budget"
                )

            else:

                explanations.append(
                    "Above preferred budget"
                )

        # Rating preference

        if preferences.get("min_rating") is not None:

            score = self.rating_score(

                restaurant,

                preferences["min_rating"]
            )

            components["rating"] = score

            rating = safe_rating(
                restaurant.get("rating")
            )

            if rating is None:

                explanations.append(
                    "Rating unavailable"
                )

            elif score == 1:

                explanations.append(
                    "Meets preferred rating"
                )

            else:

                explanations.append(
                    "Below preferred rating"
                )

        # Weighted scoring

        weighted_sum = sum(

            components[key] * self.weights[key]

            for key in components
        )

        active_weight = sum(

            self.weights[key]

            for key in components
        )

        final_score = (
            weighted_sum / active_weight
            if active_weight
            else 0.0
        )

        return {

            "personalization_score": round(
                final_score * 100,
                2
            ),

            "component_scores": {

                key: round(value, 4)

                for key, value in components.items()
            },

            "explanation": explanations
        }

    # ========================================================
    # PERSONALIZED RERANKING
    # ========================================================

    def rerank(
        self,
        restaurants,
        top_k=None,
        preferences=None
    ):

        if not restaurants:

            return []

        if preferences is None:

            preferences = self.get_preferences()

        results = []

        total = len(restaurants)

        for index, record in enumerate(
            restaurants,
            start=1
        ):

            item = deepcopy(record)

            scores = self.calculate_score(

                restaurant=item,

                rank=index,

                total_results=total,

                preferences=preferences
            )

            item["original_rank"] = index

            item["personalization_score"] = (
                scores["personalization_score"]
            )

            item["personalization_components"] = (
                scores["component_scores"]
            )

            item["personalization_reasons"] = (
                scores["explanation"]
            )

            results.append(item)

        results.sort(

            key=lambda item: (
                -item["personalization_score"],
                item["original_rank"]
            )
        )

        for rank, record in enumerate(
            results,
            start=1
        ):

            record["personalized_rank"] = rank

            record["rank"] = rank

        if top_k is not None:

            return results[
                :max(0, int(top_k))
            ]

        return results

    # ========================================================
    # USER PROFILE SUMMARY
    # ========================================================

    def profile_summary(self):

        preferences = self.get_preferences()

        active = {

            key: value

            for key, value in preferences.items()

            if value is not None
        }

        return {

            "Preferred Cuisine": (
                preferences.get("cuisine")
                or "Not specified"
            ),

            "Preferred Location": (
                preferences.get("location")
                or "Not specified"
            ),

            "Maximum Price Tier": (
                preferences.get("max_price")
                or "Not specified"
            ),

            "Minimum Rating": (
                preferences.get("min_rating")
                or "Not specified"
            ),

            "Active Preferences": len(active),

            "Profile Completeness": (
                round(len(active) / 4 * 100, 2)
            ),

            "Personalization Enabled": bool(active)
        }


# ============================================================
# STANDALONE TESTING
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("DINEIQ - PERSONALIZATION ENGINE TEST")
    print("=" * 65)

    test_restaurants = [

        {

            "id": 1000077,

            "name": "Sakura Skies",

            "location": "Torrance",

            "cuisine": "Japanese",

            "rating": 4.7,

            "price_range": 4
        },

        {

            "id": 1000140,

            "name": "The Silent Pebble",

            "location": "Carmel-by-the-Sea",

            "cuisine": "Japanese",

            "rating": 4.8,

            "price_range": 2
        },

        {

            "id": 1000018,

            "name": "The Obsidian Room",

            "location": "Downtown LA",

            "cuisine": "Experimental Japanese",

            "rating": 4.9,

            "price_range": 4
        }
    ]

    memory = ConversationMemory()

    engine = PersonalizationEngine(

        memory=memory,

        restaurants=test_restaurants
    )

    # ========================================================
    # TEST 1
    # ========================================================

    print("\nTEST 1 - DEFAULT RANKING")

    results = engine.rerank(
        test_restaurants
    )

    assert (
        results[0]["name"]
        == "Sakura Skies"
    )

    print("Original ranking preserved.")

    # ========================================================
    # TEST 2
    # ========================================================

    print("\nTEST 2 - PREFERENCE EXTRACTION")

    preference_result = engine.learn_preferences(

        "I prefer Japanese food in "
        "Carmel-by-the-Sea. "
        "My budget tier is 2. "
        "My minimum rating is 4.5."
    )

    print(
        json.dumps(
            preference_result,
            indent=4
        )
    )

    preferences = engine.get_preferences()

    assert preferences["cuisine"] == "Japanese"

    assert (
        preferences["location"]
        == "Carmel-by-the-Sea"
    )

    assert preferences["max_price"] == 2

    assert preferences["min_rating"] == 4.5

    # ========================================================
    # TEST 3
    # ========================================================

    print("\nTEST 3 - PERSONALIZED RERANKING")

    results = engine.rerank(
        test_restaurants
    )

    for item in results:

        print("\nRestaurant:", item["name"])

        print(
            "Original Rank:",
            item["original_rank"]
        )

        print(
            "Personalized Rank:",
            item["personalized_rank"]
        )

        print(
            "Personalization Score:",
            item["personalization_score"]
        )

        print("Reasons:")

        for reason in item[
            "personalization_reasons"
        ]:

            print(" -", reason)

    assert (
        results[0]["name"]
        == "The Silent Pebble"
    )

    # ========================================================
    # TEST 4
    # ========================================================

    print("\nTEST 4 - SCORE VALIDATION")

    assert all(

        0 <= item["personalization_score"] <= 100

        for item in results
    )

    print("All scores are within valid range.")

    # ========================================================
    # TEST 5
    # ========================================================

    print("\nTEST 5 - USER PROFILE")

    profile = engine.profile_summary()

    print(
        json.dumps(
            profile,
            indent=4
        )
    )

    assert profile["Active Preferences"] == 4

    assert profile["Profile Completeness"] == 100

    # ========================================================
    # TEST 6
    # ========================================================

    print("\nTEST 6 - SESSION ISOLATION")

    second_engine = PersonalizationEngine()

    assert (
        second_engine.get_preferences()["cuisine"]
        is None
    )

    print("Independent preference storage verified.")

    # ========================================================
    # TEST 7
    # ========================================================

    print("\nTEST 7 - PREFERENCE RESET")

    engine.reset_preferences()

    assert (
        engine.profile_summary()[
            "Active Preferences"
        ] == 0
    )

    print("Preference reset successful.")

    # ========================================================
    # TEST 8
    # ========================================================

    print("\nTEST 8 - ORIGINAL DATA PROTECTION")

    assert (
        "personalization_score"
        not in test_restaurants[0]
    )

    print("Original records unchanged.")

    print("\n" + "=" * 65)
    print("ALL PERSONALIZATION TESTS PASSED")
    print("=" * 65)