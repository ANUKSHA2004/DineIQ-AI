"""Generate reproducible fictional datasets for DineIQ."""

import json
import random
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

DATA.mkdir(exist_ok=True)

rng = random.Random(42)

cuisines = {
    "Japanese": ("Sakura", "Mushroom Udon"),
    "Italian": ("Oliva", "Lemon Pasta"),
    "Mexican": ("Sol", "Bean Tacos"),
    "Seafood": ("Coral", "Grilled Fish"),
    "French": ("Lumiere", "Vegetable Ratatouille"),
    "American": ("Maple", "Chicken Rice Bowl"),
    "Persian": ("Saffron", "Herbed Rice"),
    "Plant-Based": ("Willow", "Chickpea Salad")
}

locations = [
    "Torrance",
    "Pasadena",
    "Silver Lake",
    "Koreatown",
    "Malibu",
    "Glendale",
    "Long Beach",
    "Sacramento"
]

suffixes = [
    "Garden",
    "Kitchen",
    "Terrace",
    "House",
    "Table",
    "Courtyard",
    "Corner",
    "Haven"
]

atmospheres = [
    "Peaceful garden setting with elegant interiors",
    "Cozy and quiet atmosphere with soft lighting",
    "Modern minimalist dining environment",
    "Family-friendly casual dining space",
    "Scenic outdoor seating with natural lighting",
    "Traditional interiors with warm hospitality",
    "Relaxed dining space with contemporary design",
    "Intimate and peaceful evening atmosphere"
]

restaurants = []
reviews = []

for i, (cuisine, details) in enumerate(cuisines.items()):

    prefix, signature = details

    for j, location in enumerate(locations):

        item_id = 9000001 + len(restaurants)

        atmosphere = atmospheres[(i + j) % 8]

        rating = round(rng.uniform(4.1, 4.9), 1)

        price = 1 + ((i + j) % 4)

        restaurant = {
            "itemId": item_id,
            "name": f"{prefix} {suffixes[j]}",
            "location": location,
            "type": "Restaurant",
            "food_style": cuisine,
            "rating": rating,
            "price_range": price,
            "signatures": [signature],
            "vibe": atmosphere,
            "environment": atmosphere,
            "highlights": [
                "Fresh ingredients",
                "Friendly service",
                signature
            ],
            "shortcomings": "Limited seating during peak hours",
            "synthetic": True
        }

        restaurants.append(restaurant)

        reviews.append({
            "itemId": item_id,
            "rating": rng.choice([4, 5]),
            "review": (
                f"The {signature} was enjoyable. "
                f"The restaurant offers a {atmosphere.lower()}."
            ),
            "synthetic": True
        })

recipe_data = [
    (
        "Mushroom Udon",
        ["udon noodles", "mushrooms", "vegetable broth"],
        "Simmer the mushrooms in broth and add cooked noodles."
    ),
    (
        "Lemon Pasta",
        ["pasta", "lemon", "olive oil"],
        "Toss cooked pasta with lemon zest and olive oil."
    ),
    (
        "Bean Tacos",
        ["cooked beans", "tortillas", "tomatoes"],
        "Warm the tortillas and fill with beans and tomatoes."
    ),
    (
        "Grilled Fish",
        ["cooked grilled fish", "lemon", "herbs"],
        "Serve the grilled fish with lemon and fresh herbs."
    ),
    (
        "Vegetable Ratatouille",
        ["tomatoes", "zucchini", "eggplant"],
        "Simmer the chopped vegetables until tender."
    ),
    (
        "Chicken Rice Bowl",
        ["cooked chicken", "cooked rice", "cucumber"],
        "Combine warm rice and cooked chicken with cucumber."
    ),
    (
        "Herbed Rice",
        ["cooked rice", "parsley", "saffron"],
        "Combine warm rice with parsley and infused saffron."
    ),
    (
        "Chickpea Salad",
        ["cooked chickpeas", "cucumber", "tomatoes"],
        "Mix the ingredients and serve fresh."
    )
]

recipes = []

for index, (name, ingredients, instructions) in enumerate(
    recipe_data, 1
):
    recipes.append({
        "id": index,
        "name": name,
        "ingredients": ingredients,
        "instructions": instructions,
        "synthetic": True
    })

datasets = {
    "structured_restaurant_data.json": restaurants,
    "augmented_recipe_data.json": recipes,
    "augmented_user_review.json": reviews
}

assert len(restaurants) == 64
assert len(recipes) == 8
assert len(reviews) == 64

assert len({
    record["itemId"]
    for record in restaurants
}) == 64

assert all(
    0 <= record["rating"] <= 5
    for record in restaurants
)

assert all(
    1 <= record["price_range"] <= 4
    for record in restaurants
)

for filename in datasets:

    path = DATA / filename

    if path.exists():
        existing = json.loads(
            path.read_text(encoding="utf-8")
        )

        if not isinstance(existing, list) or not all(
            isinstance(item, dict)
            and item.get("synthetic") is True
            for item in existing
        ):
            raise RuntimeError(
                f"Existing non-demo data preserved: {filename}"
            )

for filename, records in datasets.items():

    path = DATA / filename

    path.write_text(
        json.dumps(
            records,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("CREATED:", filename, "| Records:", len(records))

print("\n" + "=" * 60)
print("DINEIQ DEMO DATASET VALIDATION")
print("=" * 60)

print("Restaurants:", len(restaurants))
print("Cuisine styles:", len(cuisines))
print("Locations:", len(locations))
print("Recipes:", len(recipes))
print("Reviews:", len(reviews))

print(
    "Average rating:",
    round(
        sum(r["rating"] for r in restaurants)
        / len(restaurants),
        2
    )
)

print("Unique restaurant IDs verified")
print("Rating constraints verified")
print("Price constraints verified")
print("All records explicitly marked synthetic")
print("DEMO DATASET GENERATED SUCCESSFULLY")
print("=" * 60)
