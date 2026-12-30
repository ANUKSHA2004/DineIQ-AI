# ============================================================
# DINEIQ - EXPLAINABILITY ENGINE
# Phase 7 - Transparent Recommendation Analytics
# ============================================================

import json
import math

from copy import deepcopy

from personalization_engine import (
    PersonalizationEngine,
    DEFAULT_WEIGHTS
)


class ExplainabilityEngine:

    def __init__(self, weights=None):

        self.weights = deepcopy(
            DEFAULT_WEIGHTS if weights is None else weights
        )

        if set(self.weights) != set(DEFAULT_WEIGHTS):
            raise ValueError("Invalid weight configuration")

        if any(
            not math.isfinite(value) or value < 0
            for value in self.weights.values()
        ):
            raise ValueError("Invalid weight values")

        if self.weights["relevance"] <= 0:
            raise ValueError("Relevance weight must be positive")

    def component_analysis(self, record):

        components = record.get(
            "personalization_components"
        ) or {}

        if not components:
            return []

        if not set(components).issubset(self.weights):
            raise ValueError("Unknown scoring component")

        active_weight = sum(
            self.weights[key]
            for key in components
        )

        if active_weight <= 0:
            return []

        breakdown = []

        for key, value in components.items():

            value = float(value)

            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid component score")

            weight = self.weights[key] / active_weight

            contribution = value * weight * 100

            if value >= 0.999:
                status = "Full score"

            elif value > 0:
                status = "Partial score"

            else:
                status = "No score"

            breakdown.append({

                "Factor": key.replace("_", " ").title(),

                "Component Score": round(value * 100, 2),

                "Active Weight (%)": round(weight * 100, 2),

                "Contribution": round(contribution, 4),

                "Status": status
            })

        return sorted(
            breakdown,
            key=lambda item: item["Contribution"],
            reverse=True
        )

    def rank_analysis(self, record):

        original = record.get("original_rank")

        personal = record.get("personalized_rank")

        if original is None or personal is None:
            return {

                "Original Rank": original,
                "Personalized Rank": personal,
                "Rank Change": None,
                "Movement": "Unavailable"
            }

        change = int(original) - int(personal)

        if change > 0:
            movement = "Improved"

        elif change < 0:
            movement = "Declined"

        else:
            movement = "Unchanged"

        return {

            "Original Rank": original,

            "Personalized Rank": personal,

            "Rank Change": change,

            "Movement": movement
        }

    def explain(self, record):

        breakdown = self.component_analysis(record)

        ranking = self.rank_analysis(record)

        score = record.get("personalization_score")

        reasons = record.get(
            "personalization_reasons"
        ) or []

        calculated_score = (
            round(
                sum(
                    item["Contribution"]
                    for item in breakdown
                ),
                2
            )
            if breakdown else None
        )

        verified = None

        if score is not None and calculated_score is not None:

            verified = math.isclose(
                float(score),
                calculated_score,
                abs_tol=0.02
            )

        strongest = (
            breakdown[0]["Factor"]
            if breakdown and breakdown[0]["Contribution"] > 0
            else None
        )

        return {

            "Source ID": record.get(
                "id",
                record.get("itemId")
            ),

            "Restaurant": record.get("name"),

            "Location": record.get("location"),

            "Cuisine": record.get(
                "cuisine",
                record.get("food_style")
            ),

            "Rating": record.get("rating"),

            "Price Tier": record.get("price_range"),

            "Personalization Score": score,

            "Reconstructed Score": calculated_score,

            "Score Consistency": verified,

            "Strongest Factor": strongest,

            "Ranking": ranking,

            "Reasons": deepcopy(reasons),

            "Factor Breakdown": breakdown
        }

    def explain_all(self, records):

        return [
            self.explain(record)
            for record in records or []
        ]

    def contribution_table(self, records):

        rows = []

        for record in records or []:

            explanation = self.explain(record)

            for component in explanation["Factor Breakdown"]:

                rows.append({

                    "Source ID": explanation["Source ID"],

                    "Restaurant": explanation["Restaurant"],

                    "Location": explanation["Location"],

                    **component
                })

        return rows

    def summary(self, records):

        explanations = self.explain_all(records)

        verified = sum(
            item["Score Consistency"] is True
            for item in explanations
        )

        mismatched = sum(
            item["Score Consistency"] is False
            for item in explanations
        )

        improved = sum(
            item["Ranking"]["Movement"] == "Improved"
            for item in explanations
        )

        declined = sum(
            item["Ranking"]["Movement"] == "Declined"
            for item in explanations
        )

        scores = [

            item["Personalization Score"]

            for item in explanations

            if item["Personalization Score"] is not None
        ]

        return {

            "Restaurants Explained": len(explanations),

            "Consistent Scores": verified,

            "Inconsistent Scores": mismatched,

            "Unavailable Scores": (
                len(explanations) - verified - mismatched
            ),

            "Improved Rankings": improved,

            "Declined Rankings": declined,

            "Average Preference Score": (

                round(sum(scores) / len(scores), 2)

                if scores else None
            )
        }

    def report(self, records):

        return {

            "Application": "DineIQ",

            "Method": "Weighted Score Decomposition",

            "Summary": self.summary(records),

            "Explanations": self.explain_all(records),

            "Disclaimer": (
                "Preference scores describe ranking factors. "
                "They do not measure prediction accuracy."
            )
        }


# ============================================================
# STANDALONE TESTS
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("DINEIQ - EXPLAINABILITY ENGINE TEST")
    print("=" * 65)

    engine = ExplainabilityEngine()

    personalization = PersonalizationEngine()

    restaurants = [

        {
            "id": 101,
            "name": "Test Garden",
            "location": "Pasadena",
            "cuisine": "Italian",
            "rating": 4.1,
            "price_range": 5
        },

        {
            "id": 102,
            "name": "Test Sakura",
            "location": "Torrance",
            "cuisine": "Japanese",
            "rating": 4.9,
            "price_range": 2
        },

        {
            "id": 103,
            "name": "Test Sakura",
            "location": "Gardena",
            "cuisine": "Japanese",
            "rating": 4.6,
            "price_range": 3
        }
    ]

    original_data = deepcopy(restaurants)

    preferences = {

        "cuisine": "Japanese",

        "location": "Torrance",

        "max_price": 3,

        "min_rating": 4.5
    }

    ranked = personalization.rerank(

        restaurants,

        preferences=preferences
    )

    print("\nTEST 1 - COMPONENT ANALYSIS")

    breakdown = engine.component_analysis(ranked[0])

    assert len(breakdown) == 5

    print(json.dumps(breakdown, indent=4))

    print("\nTEST 2 - WEIGHT NORMALIZATION")

    total_weight = sum(

        factor["Active Weight (%)"]

        for factor in breakdown
    )

    assert abs(total_weight - 100) < 0.1

    print("Normalized weight:", total_weight)

    print("\nTEST 3 - SCORE RECONSTRUCTION")

    explanations = engine.explain_all(ranked)

    assert all(

        item["Score Consistency"] is True

        for item in explanations
    )

    print("All recommendation scores verified")

    print("\nTEST 4 - RANK MOVEMENT")

    assert any(

        item["Ranking"]["Movement"] == "Improved"

        for item in explanations
    )

    print("Ranking movement verified")

    print("\nTEST 5 - DUPLICATE RESTAURANT NAMES")

    source_ids = [

        item["Source ID"]

        for item in explanations
    ]

    assert len(set(source_ids)) == 3

    print("Unique source identities preserved")

    print("\nTEST 6 - MISSING DATA")

    empty = engine.explain({})

    assert empty["Score Consistency"] is None

    assert empty["Factor Breakdown"] == []

    print("Missing data handled successfully")

    print("\nTEST 7 - ORIGINAL DATA PROTECTION")

    assert restaurants == original_data

    print("Original records unchanged")

    print("\nTEST 8 - EXPLANATION REPORT")

    report = engine.report(ranked)

    assert len(report["Explanations"]) == 3

    json.dumps(report, ensure_ascii=False)

    print(json.dumps(report["Summary"], indent=4))

    print("\nTEST 9 - INCORRECT SCORE DETECTION")

    modified = deepcopy(ranked[0])

    modified["personalization_score"] += 10

    assert engine.explain(
        modified
    )["Score Consistency"] is False

    print("Incorrect score detected successfully")

    print("\n" + "=" * 65)

    print("ALL EXPLAINABILITY TESTS PASSED")

    print("=" * 65)
