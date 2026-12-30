# ============================================================
# DINEIQ - INTELLIGENT RESTAURANT DISCOVERY PLATFORM
# Phase 2 - Generative AI and RAG Integration
# ============================================================

import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent / ".env")

import gradio as gr
import pandas as pd
import plotly.express as px
import json
import html

from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ai_assistant import ask_dineiq


# ============================================================
# DATA LOADING
# ============================================================

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"


def load_json(filename):

    path = DATA / filename

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


restaurants = load_json(
    "structured_restaurant_data.json"
)

recipes = load_json(
    "augmented_recipe_data.json"
)

reviews = load_json(
    "augmented_user_review.json"
)

if not recipes:
    recipes = load_json("augmented_food_recipe.json")


# ============================================================
# DATA PREPROCESSING
# ============================================================

df = pd.DataFrame(restaurants)

if df.empty:
    raise ValueError("Restaurant dataset is empty.")


columns = [
    "name",
    "location",
    "type",
    "food_style",
    "rating",
    "price_range",
    "signatures",
    "vibe",
    "environment",
    "shortcomings",
    "itemId"
]


for col in columns:

    if col not in df.columns:
        df[col] = None


def clean(value):

    if isinstance(value, list):
        return ", ".join(map(str, value))

    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)

    if pd.isna(value):
        return ""

    return str(value)


for col in columns:

    if col not in ["rating", "price_range"]:
        df[col] = df[col].apply(clean)


df["rating"] = pd.to_numeric(
    df["rating"],
    errors="coerce"
)

df["price_range"] = pd.to_numeric(
    df["price_range"],
    errors="coerce"
)


# ============================================================
# DATA QUALITY CHECKS
# ============================================================

invalid_prices = int(
    (
        df["price_range"].notna()
        & ~df["price_range"].isin([1, 2, 3, 4, 5])
    ).sum()
)

invalid_ratings = int(
    (
        df["rating"].notna()
        & ~df["rating"].between(0, 5)
    ).sum()
)

duplicate_count = int(
    df.duplicated(
        subset=["name", "location"]
    ).sum()
)

# Keep original JSON files unchanged

df.loc[
    ~df["price_range"].isin([1, 2, 3, 4, 5]),
    "price_range"
] = float("nan")

df.loc[
    ~df["rating"].between(0, 5),
    "rating"
] = float("nan")


# ============================================================
# CONTENT-BASED RECOMMENDATION ENGINE
# ============================================================

df["combined_text"] = (
    df["name"] + " " +
    df["location"] + " " +
    df["food_style"] + " " +
    df["type"] + " " +
    df["signatures"] + " " +
    df["vibe"] + " " +
    df["environment"]
)


vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

vectors = vectorizer.fit_transform(
    df["combined_text"]
)


# ============================================================
# RESTAURANT CARDS
# ============================================================

def restaurant_cards(data):

    if data.empty:
        return "<p>No matching restaurants found.</p>"

    output = '<div class="restaurant-grid">'

    for _, row in data.iterrows():

        name = html.escape(
            row["name"] or "Unknown"
        )

        location = html.escape(
            row["location"] or "Not available"
        )

        cuisine = html.escape(
            row["food_style"] or "Not available"
        )

        dishes = html.escape(
            row["signatures"] or "Not available"
        )

        environment = html.escape(
            row["environment"] or "Not available"
        )

        rating = (
            f'{row["rating"]:.1f}'
            if pd.notna(row["rating"])
            else "N/A"
        )

        price = (
            "$" * int(row["price_range"])
            if pd.notna(row["price_range"])
            else "N/A"
        )

        match = ""

        if "similarity" in row.index:

            match = f"""
            <div class="match">
                Text similarity: {row["similarity"]:.1%}
            </div>
            """

        output += f"""
        <div class="restaurant-card">

            <div class="rating">
                ★ {rating}
            </div>

            <h3>{name}</h3>

            <p>📍 {location}</p>

            <div class="cuisine">
                {cuisine}
            </div>

            <p><b>Price</b> &nbsp; {price}</p>

            <p><b>Signature Dishes</b></p>

            <p>{dishes}</p>

            <p class="description">
                {environment}
            </p>

            {match}

        </div>
        """

    return output + "</div>"


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend(query, top_k=5):

    if not query.strip():
        return "Please enter your food preferences."

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        vectors
    ).flatten()

    indices = scores.argsort()[::-1][:int(top_k)]

    result = df.iloc[indices].copy()

    result["similarity"] = scores[indices]

    result = result[
        result["similarity"] > 0
    ]

    if result.empty:
        return "No matching restaurants found."

    return restaurant_cards(result)


# ============================================================
# ADVANCED SEARCH AND FILTERS
# ============================================================

def discover(search, cuisine, location, rating, price):

    result = df.copy()

    if search.strip():

        result = result[
            result["combined_text"].str.contains(
                search.strip(),
                case=False,
                regex=False,
                na=False
            )
        ]

    if cuisine != "All":

        result = result[
            result["food_style"] == cuisine
        ]

    if location != "All":

        result = result[
            result["location"] == location
        ]

    if rating > 0:

        result = result[
            result["rating"] >= rating
        ]

    if price != "All":

        result = result[
            result["price_range"] == len(price)
        ]

    result = result.sort_values(
        "rating",
        ascending=False
    )

    return (
        f"### {len(result)} Restaurants Found",
        restaurant_cards(result)
    )


# ============================================================
# PLOTLY ANALYTICS
# ============================================================

def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font_color="#e2e8f0",
        height=380,
        margin=dict(
            l=30,
            r=30,
            t=65,
            b=40
        ),
        title_font_size=18
    )

    return fig


def cuisine_chart():

    data = (
        df["food_style"]
        .replace("", "Unknown")
        .value_counts()
        .head(10)
        .reset_index()
    )

    data.columns = ["Cuisine", "Count"]

    fig = px.bar(
        data,
        x="Count",
        y="Cuisine",
        orientation="h",
        title="Top 10 Cuisine Styles",
        color="Count",
        color_continuous_scale="Teal"
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    return style_chart(fig)


def rating_chart():

    fig = px.histogram(
        df.dropna(subset=["rating"]),
        x="rating",
        nbins=15,
        title="Restaurant Rating Distribution",
        color_discrete_sequence=["#a78bfa"]
    )

    return style_chart(fig)


def location_chart():

    data = (
        df["location"]
        .replace("", "Unknown")
        .value_counts()
        .head(10)
        .reset_index()
    )

    data.columns = ["Location", "Count"]

    fig = px.pie(
        data,
        names="Location",
        values="Count",
        hole=0.60,
        title="Top 10 Restaurant Locations",
        color_discrete_sequence=(
            px.colors.qualitative.Pastel
        )
    )

    return style_chart(fig)


def price_chart():

    fig = px.scatter(
        df.dropna(
            subset=["rating", "price_range"]
        ),
        x="price_range",
        y="rating",
        hover_name="name",
        hover_data=[
            "location",
            "food_style"
        ],
        title="Price vs Restaurant Rating",
        color="rating",
        color_continuous_scale="Viridis"
    )

    fig.update_xaxes(
        tickvals=[1, 2, 3, 4, 5],
        ticktext=[
            "$",
            "$$",
            "$$$",
            "$$$$",
            "$$$$$"
        ]
    )

    return style_chart(fig)


# ============================================================
# RECIPE EXPLORER
# ============================================================

def explore_recipes(query):

    if not isinstance(recipes, list):
        return recipes

    results = [
        recipe for recipe in recipes
        if query.lower() in json.dumps(
            recipe,
            ensure_ascii=False
        ).lower()
    ]

    return results[:10]


# ============================================================
# CUSTOMER REVIEW EXPLORER
# ============================================================

def explore_reviews(query):

    if not isinstance(reviews, list):
        return reviews

    results = [
        review for review in reviews
        if query.lower() in json.dumps(
            review,
            ensure_ascii=False
        ).lower()
    ]

    return results[:20]


# ============================================================
# AI ASSISTANT
# ============================================================

def run_ai_assistant(question, top_k, min_rating):

    if not question or not question.strip():

        return (
            "Please enter your question.",
            [],
            "Waiting for a question"
        )

    try:

        answer, sources = ask_dineiq(
            question=question,
            top_k=int(top_k),
            min_rating=float(min_rating)
        )

        if not sources:
            status = "No matching records or retrieval unavailable"

        elif "Semantic Search Fallback" in answer:
            status = "Semantic Search Mode"

        else:
            status = "RAG Response Generated"

        return answer, sources, status

    except Exception as error:

        print("AI Assistant Error:", error)

        return (
            "Unable to generate a response. Check the terminal.",
            [],
            "Error"
        )


def clear_assistant():

    return (
        "",
        "",
        [],
        "Ready"
    )


# ============================================================
# PREMIUM DARK THEME
# ============================================================

css = """

.gradio-container {
    max-width: 1450px !important;
    margin: auto !important;
    background: #080e1a !important;
    padding: 24px !important;
}

body {
    background: #080e1a !important;
}

.hero {
    background: linear-gradient(
        120deg,
        #102a43,
        #064e3b,
        #0f766e
    );
    padding: 38px;
    border-radius: 22px;
    margin-bottom: 18px;
    border: 1px solid #275751;
}

.hero h1 {
    color: white !important;
    font-size: 46px !important;
    font-weight: 800 !important;
    margin: 0;
}

.hero p {
    color: #cbd5e1 !important;
    font-size: 17px;
}

.badge {
    display: inline-block;
    background: #134e4a;
    color: #5eead4;
    padding: 7px 15px;
    border-radius: 30px;
    font-size: 12px;
    margin-bottom: 14px;
    letter-spacing: 2px;
}

.ai-hero {
    background: linear-gradient(
        125deg,
        #172554,
        #312e81,
        #4c1d95
    );
    padding: 32px;
    border-radius: 20px;
    margin: 15px 0;
    border: 1px solid #5145a6;
}

.ai-hero h1 {
    color: #ffffff !important;
    font-size: 36px !important;
    font-weight: 800 !important;
}

.ai-hero p {
    color: #ddd6fe !important;
    font-size: 16px;
}

.ai-badge {
    display: inline-block;
    background: #4338ca;
    color: white;
    padding: 7px 14px;
    border-radius: 20px;
    font-size: 12px;
    letter-spacing: 2px;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 12px;
    margin: 20px 0;
}

.kpi {
    background: #111827;
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #263449;
    transition: 0.25s;
}

.kpi:hover {
    transform: translateY(-4px);
    border-color: #2dd4bf;
}

.kpi-title {
    color: #94a3b8;
    font-size: 13px;
}

.kpi-value {
    color: #5eead4;
    font-size: 29px;
    font-weight: 800;
    margin-top: 10px;
}

.restaurant-grid {
    display: grid;
    grid-template-columns: repeat(
        auto-fit,
        minmax(min(100%, 290px), 1fr)
    );
    gap: 18px;
}

.restaurant-card {
    background: #111827;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #273449;
    transition: 0.3s;
    overflow-wrap: anywhere;
}

.restaurant-card:hover {
    border-color: #14b8a6;
    transform: translateY(-5px);
}

.restaurant-card h3 {
    color: white !important;
    font-size: 20px !important;
}

.restaurant-card p {
    color: #cbd5e1 !important;
    font-size: 14px;
}

.rating {
    float: right;
    background: #065f46;
    color: #a7f3d0;
    padding: 6px 12px;
    border-radius: 10px;
    font-weight: bold;
}

.cuisine {
    display: inline-block;
    background: #312e81;
    color: #c7d2fe;
    padding: 6px 12px;
    border-radius: 8px;
    margin: 10px 0;
}

.match {
    color: #5eead4;
    border-top: 1px solid #334155;
    padding-top: 12px;
    margin-top: 15px;
    font-weight: bold;
}

.description {
    color: #94a3b8 !important;
}

.ai-response {
    background: #111827;
    border: 1px solid #334155;
    padding: 24px;
    border-radius: 18px;
    min-height: 120px;
}

.footer {
    text-align: center;
    padding: 25px;
    color: #94a3b8;
    font-size: 13px;
}

@media (max-width: 1000px) {
    .kpi-grid {
        grid-template-columns: repeat(3, 1fr);
    }
}

@media (max-width: 600px) {
    .kpi-grid {
        grid-template-columns: repeat(2, 1fr);
    }

    .hero h1 {
        font-size: 32px !important;
    }

    .hero {
        padding: 22px;
    }
}

"""


# ============================================================
# KPI METRICS
# ============================================================

average_rating = (
    f"{df['rating'].mean():.2f}"
    if df["rating"].notna().any()
    else "N/A"
)


metrics = [
    ("Restaurants", len(df)),

    (
        "Locations",
        df["location"].replace("", pd.NA).nunique()
    ),

    (
        "Cuisine Styles",
        df["food_style"].replace("", pd.NA).nunique()
    ),

    ("Average Rating", average_rating),

    ("Recipes", len(recipes)),

    ("User Reviews", len(reviews))
]


kpi_html = '<div class="kpi-grid">'


for title, value in metrics:

    kpi_html += f"""

    <div class="kpi">

        <div class="kpi-title">
            {title}
        </div>

        <div class="kpi-value">
            {value}
        </div>

    </div>

    """


kpi_html += "</div>"


# ============================================================
# GRADIO APPLICATION
# ============================================================

css += '\n\n/* DineIQ Phase 8 */\n\n.gradio-container {\n    max-width: 1500px !important;\n    margin: auto !important;\n    padding: 20px !important;\n}\n\n.hero {\n    padding: 30px 36px !important;\n    border-radius: 22px !important;\n    margin-bottom: 16px !important;\n}\n\n.hero h1 {\n    font-size: clamp(32px, 4vw, 48px) !important;\n    line-height: 1.15 !important;\n    margin-bottom: 10px !important;\n}\n\n.hero p {\n    font-size: 17px !important;\n    line-height: 1.65 !important;\n    max-width: 950px;\n}\n\n.ai-hero {\n    padding: 28px 32px !important;\n    border-radius: 22px !important;\n    margin-bottom: 16px !important;\n}\n\n.ai-hero h1 {\n    font-size: clamp(28px, 3vw, 40px) !important;\n}\n\n.ai-hero p {\n    font-size: 16px !important;\n    line-height: 1.65 !important;\n}\n\n.kpi-grid {\n    display: grid !important;\n    grid-template-columns:\n        repeat(auto-fit, minmax(155px, 1fr)) !important;\n    gap: 14px !important;\n    margin: 18px 0 !important;\n}\n\n.kpi {\n    padding: 20px !important;\n    border-radius: 18px !important;\n    min-width: 0 !important;\n    transition:\n        transform 0.2s ease,\n        border-color 0.2s ease;\n}\n\n.kpi:hover {\n    transform: translateY(-3px);\n    border-color: #2dd4bf !important;\n}\n\n.kpi-title {\n    font-size: 14px !important;\n    line-height: 1.5 !important;\n}\n\n.kpi-value {\n    font-size: 30px !important;\n    font-weight: 700 !important;\n    font-variant-numeric: tabular-nums;\n}\n\n.restaurant-grid {\n    display: grid !important;\n    grid-template-columns:\n        repeat(auto-fit, minmax(min(100%, 300px), 1fr))\n        !important;\n    gap: 18px !important;\n}\n\n.restaurant-card {\n    border-radius: 18px !important;\n    overflow-wrap: anywhere;\n    transition:\n        transform 0.2s ease,\n        box-shadow 0.2s ease;\n}\n\n.restaurant-card:hover {\n    transform: translateY(-3px);\n    box-shadow: 0 8px 24px rgba(0,0,0,0.16);\n}\n\n.gradio-container textarea,\n.gradio-container input[type="text"] {\n    font-size: 16px !important;\n    line-height: 1.6 !important;\n}\n\n.gradio-container textarea::placeholder,\n.gradio-container input::placeholder {\n    opacity: 0.85 !important;\n}\n\n.gradio-container button:focus-visible,\n.gradio-container textarea:focus-visible,\n.gradio-container input:focus-visible {\n    outline: 3px solid #2dd4bf !important;\n    outline-offset: 3px;\n}\n\n.gradio-container table {\n    font-variant-numeric: tabular-nums;\n}\n\n.gradio-container table th {\n    font-weight: 650 !important;\n    word-break: normal !important;\n}\n\n.gradio-container table td {\n    line-height: 1.55 !important;\n    word-break: normal !important;\n}\n\n.gradio-container .message {\n    line-height: 1.75 !important;\n    overflow-wrap: anywhere;\n}\n\n.gradio-container .message table {\n    display: block;\n    overflow-x: auto;\n    max-width: 100%;\n}\n\n.gradio-container .message table th,\n.gradio-container .message table td {\n    min-width: 105px;\n    padding: 12px !important;\n}\n\n.gradio-container .message table th:first-child,\n.gradio-container .message table td:first-child {\n    min-width: 160px;\n}\n\n.gradio-container .plot-container {\n    border-radius: 16px !important;\n}\n\n.footer {\n    padding: 24px 12px !important;\n    margin-top: 30px !important;\n    text-align: center;\n}\n\n@media (max-width: 900px) {\n\n    .gradio-container {\n        padding: 14px !important;\n    }\n\n    .kpi-grid {\n        grid-template-columns:\n            repeat(3, minmax(0, 1fr)) !important;\n    }\n\n    .hero,\n    .ai-hero {\n        padding: 24px !important;\n    }\n}\n\n@media (max-width: 600px) {\n\n    .gradio-container {\n        padding: 9px !important;\n    }\n\n    .kpi-grid {\n        grid-template-columns:\n            repeat(2, minmax(0, 1fr)) !important;\n        gap: 10px !important;\n    }\n\n    .kpi {\n        padding: 14px !important;\n    }\n\n    .kpi-title {\n        font-size: 12px !important;\n    }\n\n    .kpi-value {\n        font-size: 24px !important;\n    }\n\n    .hero,\n    .ai-hero {\n        padding: 18px !important;\n        border-radius: 16px !important;\n    }\n\n    .hero h1 {\n        font-size: 32px !important;\n    }\n\n    .hero p,\n    .ai-hero p {\n        font-size: 15px !important;\n    }\n\n    .restaurant-grid {\n        grid-template-columns: 1fr !important;\n    }\n}\n\n@media (prefers-reduced-motion: reduce) {\n\n    .kpi,\n    .restaurant-card {\n        transition: none !important;\n        transform: none !important;\n    }\n}\n'

with gr.Blocks(

    title="DineIQ | AI-Powered Restaurant Intelligence",

    theme=gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="violet",
        neutral_hue="slate"
    ),

    css=css

) as app:


    # ========================================================
    # HEADER
    # ========================================================

    gr.HTML("""

    <div class="hero">

        <div class="badge">
            GENERATIVE AI • SEMANTIC SEARCH • RAG
        </div>

        <h1>DineIQ</h1>

        <p>
            Discover restaurants, explore culinary insights
            and receive AI-powered dining recommendations.
        </p>

    </div>

    """)


    gr.HTML(kpi_html)


    with gr.Tabs():


        # ====================================================
        # TAB 1 - OVERVIEW
        # ====================================================

        with gr.Tab("📊 Overview"):

            gr.Markdown("## Restaurant Analytics")

            with gr.Row():

                gr.Plot(
                    value=cuisine_chart(),
                    show_label=False
                )

                gr.Plot(
                    value=rating_chart(),
                    show_label=False
                )

            with gr.Row():

                gr.Plot(
                    value=location_chart(),
                    show_label=False
                )

                gr.Plot(
                    value=price_chart(),
                    show_label=False
                )

            gr.Markdown("## Top Rated Restaurants")

            gr.HTML(
                restaurant_cards(
                    df.sort_values(
                        "rating",
                        ascending=False
                    ).head(6)
                )
            )


        # ====================================================
        # TAB 2 - GENERATIVE AI ASSISTANT
        # ====================================================



        with gr.Tab("💜 Personal AI"):

            from memory_engine import ConversationMemory
            from personalization_engine import PersonalizationEngine
            from agent_engine import get_agent

            import plotly.graph_objects as go
            import pandas as pd
            import html
            import time
            import traceback

            # ========================================================
            # SESSION MEMORY
            # ========================================================

            personal_state = gr.State(
                value=ConversationMemory().export()
            )

            # ========================================================
            # HEADER
            # ========================================================

            gr.HTML("""
            <div style="
                background:linear-gradient(
                    125deg,
                    #111827,
                    #4c1d95,
                    #0f766e
                );
                padding:38px;
                border-radius:24px;
                border:1px solid #6d28d9;
                margin-bottom:20px;">

                <div style="
                    color:#c4b5fd;
                    font-size:13px;
                    font-weight:600;
                    letter-spacing:3px;">

                    MEMORY · PERSONALIZATION · AGENTIC AI

                </div>

                <h1 style="
                    color:white;
                    font-size:40px;
                    margin:16px 0;">

                    Personal Dining Assistant

                </h1>

                <p style="
                    color:#e2e8f0;
                    font-size:17px;
                    line-height:1.7;">

                    Discover restaurants tailored to your preferences.
                    Ask follow-up questions and explore personalized
                    dining recommendations in your current session.

                </p>

            </div>
            """)

            # ========================================================
            # MEMORY METRICS
            # ========================================================

            def personal_cards(memory):

                stats = memory.statistics()

                cards = [

                    (
                        "Conversations",
                        stats["Conversation Turns"],
                        "#a78bfa"
                    ),

                    (
                        "Remembered Places",
                        stats["Remembered Restaurants"],
                        "#2dd4bf"
                    ),

                    (
                        "Saved Preferences",
                        stats["Active Preferences"],
                        "#fbbf24"
                    ),

                    (
                        "Stored Recipes",
                        stats["Remembered Recipes"],
                        "#38bdf8"
                    )
                ]

                output = """
                <div style="
                    display:grid;
                    grid-template-columns:
                    repeat(auto-fit,minmax(160px,1fr));
                    gap:15px;
                    margin:12px 0;">
                """

                for label, value, color in cards:

                    output += f"""
                    <div style="
                        background:#111827;
                        border:1px solid #334155;
                        padding:24px;
                        border-radius:18px;">

                        <div style="
                            color:#94a3b8;
                            font-size:14px;">

                            {html.escape(str(label))}

                        </div>

                        <div style="
                            color:{color};
                            font-size:32px;
                            font-weight:700;
                            margin-top:12px;">

                            {html.escape(str(value))}

                        </div>

                    </div>
                    """

                return output + "</div>"

            personal_metrics = gr.HTML(
                value=personal_cards(
                    ConversationMemory()
                )
            )

            # ========================================================
            # USER PROFILE
            # ========================================================

            gr.Markdown("## 👤 Your Dining Preferences")

            with gr.Row():

                personal_cuisine = gr.Textbox(
                    label="Preferred Cuisine",
                    placeholder="Japanese, Italian, Indian..."
                )

                personal_location = gr.Textbox(
                    label="Preferred Location",
                    placeholder="Torrance, Pasadena..."
                )

            with gr.Row():

                personal_budget = gr.Dropdown(

                    choices=[
                        "No preference",
                        "1",
                        "2",
                        "3",
                        "4",
                        "5"
                    ],

                    value="No preference",

                    label="Preferred Maximum Price Tier"
                )

                personal_rating = gr.Slider(

                    minimum=0,

                    maximum=5,

                    value=0,

                    step=0.1,

                    label="Preferred Minimum Rating"
                )

            with gr.Row():

                personal_save = gr.Button(
                    "💾 Save Preferences",
                    variant="primary"
                )

                personal_reset_preferences = gr.Button(
                    "Reset Preferences"
                )

            personal_profile = gr.JSON(
                label="Current Preference Profile",
                value=PersonalizationEngine().profile_summary()
            )

            personal_profile_status = gr.Textbox(
                label="Profile Status",
                value="No preferences saved",
                interactive=False
            )

            gr.Markdown(
                "*Saved preferences influence ranking. "
                "Explicit requirements in a search take priority. "
                "Preferences remain within the current session.*"
            )

            gr.Markdown("---")

            # ========================================================
            # CHAT INTERFACE
            # ========================================================

            gr.Markdown("## 💬 Memory-Enabled Assistant")

            personal_chat = gr.Chatbot(

                type="messages",

                height=420,

                label="DineIQ Personal AI",

                latex_delimiters=[]
            )

            personal_question = gr.Textbox(

                label="Ask your personal assistant",

                placeholder=(
                    "Recommend three Japanese restaurants..."
                ),

                lines=3
            )

            with gr.Row():

                personal_submit = gr.Button(
                    "✨ Ask Personal AI",
                    variant="primary"
                )

                personal_clear = gr.Button(
                    "🗑️ Clear All Memory"
                )

            personal_status = gr.Textbox(
                label="Execution Status",
                value="Personal assistant ready",
                interactive=False
            )

            gr.Examples(

                examples=[

                    [
                        "Recommend five Japanese restaurants "
                        "with a peaceful atmosphere."
                    ],

                    [
                        "Which one is the cheapest?"
                    ],

                    [
                        "What is its signature dish?"
                    ],

                    [
                        "Where is it located?"
                    ],

                    [
                        "Which one is the highest rated?"
                    ],

                    [
                        "Compare them."
                    ],

                    [
                        "Suggest a similar recipe for it."
                    ]
                ],

                inputs=personal_question
            )

            gr.Markdown("---")

            # ========================================================
            # PERSONALIZED RESULTS
            # ========================================================

            gr.Markdown("## 🎯 Personalized Recommendations")

            personal_columns = [

                "Original Rank",

                "Personal Rank",

                "Restaurant",

                "Location",

                "Cuisine",

                "Rating",

                "Price Tier",

                "Preference Score"
            ]

            personal_table = gr.Dataframe(

                value=pd.DataFrame(
                    columns=personal_columns
                ),

                interactive=False,

                label="Personalized Restaurant Ranking"
            )

            gr.Markdown(
                "*Preference scores range from 0 to 100. "
                "They represent weighted matching scores, "
                "not prediction accuracy or confidence.*"
            )

            with gr.Row():

                personal_score_plot = gr.Plot(
                    label="Preference Matching"
                )

                personal_rank_plot = gr.Plot(
                    label="Ranking Comparison"
                )

            with gr.Accordion(
                "🔍 Why These Restaurants?",
                open=True
            ):

                personal_explanations = gr.JSON(
                    label="Personalization Evidence"
                )

            with gr.Accordion(
                "🧠 Conversation Memory",
                open=False
            ):

                personal_memory_view = gr.JSON(
                    label="Current Session Memory"
                )

            with gr.Accordion(
                "⚙️ Agent Execution Details",
                open=False
            ):

                personal_execution = gr.JSON(
                    label="Execution Details"
                )

            # ========================================================
            # VISUALIZATION
            # ========================================================

            def personal_charts(records):

                if not records:
                    return None, None

                names = [
                    str(record.get("name", "N/A"))
                    for record in records
                ]

                scores = [
                    record.get("personalization_score", 0)
                    for record in records
                ]

                original = [
                    record.get("original_rank", i)
                    for i, record in enumerate(records, 1)
                ]

                personalized = [
                    record.get("personalized_rank", i)
                    for i, record in enumerate(records, 1)
                ]

                score_fig = go.Figure(

                    go.Bar(

                        x=scores,

                        y=names,

                        orientation="h",

                        marker=dict(
                            color=scores,
                            colorscale="Viridis",
                            cmin=0,
                            cmax=100
                        ),

                        text=[
                            f"{score:.2f}"
                            for score in scores
                        ],

                        textposition="auto"
                    )
                )

                score_fig.update_layout(

                    title="Personalization Scores",

                    template="plotly_dark",

                    paper_bgcolor="#111827",

                    plot_bgcolor="#111827",

                    xaxis=dict(
                        range=[0, 105],
                        title="Weighted Score"
                    ),

                    yaxis=dict(
                        autorange="reversed",
                        automargin=True
                    ),

                    height=400
                )

                rank_fig = go.Figure()

                rank_fig.add_trace(

                    go.Bar(

                        name="Original Rank",

                        x=names,

                        y=original,

                        marker_color="#818cf8"
                    )
                )

                rank_fig.add_trace(

                    go.Bar(

                        name="Personalized Rank",

                        x=names,

                        y=personalized,

                        marker_color="#2dd4bf"
                    )
                )

                rank_fig.update_layout(

                    title="Ranking Comparison",

                    template="plotly_dark",

                    paper_bgcolor="#111827",

                    plot_bgcolor="#111827",

                    barmode="group",

                    yaxis_title="Rank — lower is better",

                    yaxis=dict(
                        dtick=1
                    ),

                    height=400
                )

                return score_fig, rank_fig

            # ========================================================
            # PROFILE MANAGEMENT
            # ========================================================

            def save_personal_preferences(
                state,
                cuisine,
                location,
                budget,
                rating
            ):

                memory = ConversationMemory(state)

                engine = PersonalizationEngine(
                    memory=memory
                )

                engine.reset_preferences()

                engine.set_preferences(

                    cuisine=(
                        cuisine.strip()
                        if cuisine
                        else None
                    ),

                    location=(
                        location.strip()
                        if location
                        else None
                    ),

                    max_price=(
                        int(budget)
                        if budget
                        and budget != "No preference"
                        else None
                    ),

                    min_rating=(
                        float(rating)
                        if rating
                        else None
                    )
                )

                return (

                    memory.export(),

                    engine.profile_summary(),

                    "Preferences saved for your next search.",

                    personal_cards(memory),

                    memory.statistics()
                )

            personal_save.click(

                fn=save_personal_preferences,

                inputs=[

                    personal_state,

                    personal_cuisine,

                    personal_location,

                    personal_budget,

                    personal_rating
                ],

                outputs=[

                    personal_state,

                    personal_profile,

                    personal_profile_status,

                    personal_metrics,

                    personal_memory_view
                ]
            )

            def reset_personal_preferences(state):

                memory = ConversationMemory(state)

                engine = PersonalizationEngine(
                    memory=memory
                )

                engine.reset_preferences()

                return (

                    memory.export(),

                    engine.profile_summary(),

                    "Preferences reset.",

                    personal_cards(memory),

                    memory.statistics(),

                    "",

                    "",

                    "No preference",

                    0
                )

            personal_reset_preferences.click(

                fn=reset_personal_preferences,

                inputs=personal_state,

                outputs=[

                    personal_state,

                    personal_profile,

                    personal_profile_status,

                    personal_metrics,

                    personal_memory_view,

                    personal_cuisine,

                    personal_location,

                    personal_budget,

                    personal_rating
                ]
            )

            # ========================================================
            # MAIN PERSONALIZED AI
            # ========================================================


            def _dq_compare(q):
                import re
                text = " ".join(str(q).casefold().split()).rstrip(" .!?")
                pattern = (
                    r"(?:(?:can|could|would) you )?(?:please )?compare "
                    r"(?:all (?:of )?)?(?:(?:the )?(?:previously (?:recommended|suggested)|"
                    r"previous|last recommended) (?:restaurants|places|results|recommendations)|"
                    r"(?:the )?(?:restaurants|places) you (?:recommended|suggested)(?: earlier)?|"
                    r"them|these restaurants|those restaurants)"
                )
                return "Compare them." if re.fullmatch(pattern, text) else q



            def _dq_view(fn):
                from functools import wraps

                @wraps(fn)
                def render(*args, **kwargs):
                    import pandas as pd

                    result = fn(*args, **kwargs)

                    if not isinstance(result, (tuple, list)):
                        return result

                    if len(result) < 9:
                        return result

                    output = list(result)

                    table = output[6]
                    score = output[7]
                    rank = output[8]

                    if table is None:
                        return result

                    columns = [
                        "Original Rank",
                        "Personal Rank",
                        "Restaurant",
                        "Location",
                        "Cuisine",
                        "Rating",
                        "Price Tier",
                        "Preference Score"
                    ]

                    if isinstance(table, pd.DataFrame):
                        df = table.copy()

                    elif isinstance(table, list) and table:
                        if isinstance(table[0], dict):
                            df = pd.DataFrame(table)
                        else:
                            df = pd.DataFrame(
                                table,
                                columns=columns
                            )
                    else:
                        return result

                    if df.empty:
                        return result

                    if not set(columns).issubset(df.columns):
                        return result

                    def clean(value):
                        if pd.isna(value):
                            return "N/A"

                        if str(value).strip().lower() in (
                            "", "none", "null", "nan"
                        ):
                            return "N/A"

                        return value

                    for col in [
                        "Restaurant",
                        "Location",
                        "Cuisine",
                        "Price Tier"
                    ]:
                        df[col] = df[col].map(clean)

                    labels = [
                        f"{i}. {name} — {location}"
                        for i, (name, location) in enumerate(
                            zip(
                                df["Restaurant"],
                                df["Location"]
                            ),
                            1
                        )
                    ]

                    values = pd.to_numeric(
                        df["Preference Score"],
                        errors="coerce"
                    ).tolist()

                    height = max(
                        380,
                        170 + len(labels) * 54
                    )

                    if score is not None and len(score.data):

                        score.data[0].update(
                            x=values,
                            y=labels,
                            orientation="h",
                            marker=dict(
                                color=values,
                                colorscale="Viridis",
                                cmin=0,
                                cmax=100
                            ),
                            text=values,
                            texttemplate="%{text:.2f}",
                            textposition="inside",
                            hovertemplate=(
                                "%{y}<br>"
                                "Preference score: %{x:.2f}"
                                "<extra></extra>"
                            )
                        )

                        score.update_layout(
                            title="Preference Match Scores",
                            height=height,
                            bargap=0.24,
                            margin=dict(
                                l=20,
                                r=30,
                                t=70,
                                b=60
                            )
                        )

                        score.update_yaxes(
                            type="category",
                            categoryorder="array",
                            categoryarray=labels,
                            autorange="reversed",
                            automargin=True
                        )

                        score.update_xaxes(
                            range=[0, 100],
                            autorange=False,
                            title="Weighted preference score"
                        )

                    if rank is not None and len(rank.data) >= 2:

                        rank.data[0].update(
                            x=labels,
                            y=df["Original Rank"].tolist(),
                            name="Original Rank",
                            marker_color="#818cf8"
                        )

                        rank.data[1].update(
                            x=labels,
                            y=df["Personal Rank"].tolist(),
                            name="Personalized Rank",
                            marker_color="#2dd4bf"
                        )

                        rank.update_layout(
                            title="Ranking Comparison",
                            barmode="group",
                            height=height,
                            legend=dict(
                                orientation="h",
                                yanchor="bottom",
                                y=1.02,
                                xanchor="left",
                                x=0
                            ),
                            margin=dict(
                                l=35,
                                r=25,
                                t=105,
                                b=100
                            )
                        )

                        rank.update_xaxes(
                            type="category",
                            categoryorder="array",
                            categoryarray=labels,
                            tickangle=-35,
                            automargin=True
                        )

                        rank.update_yaxes(
                            dtick=1,
                            rangemode="tozero",
                            autorange=True,
                            title="Rank (lower is better)"
                        )

                    if isinstance(table, pd.DataFrame):
                        output[6] = df

                    elif isinstance(table[0], dict):
                        output[6] = df.to_dict("records")

                    else:
                        output[6] = df.values.tolist()

                    return tuple(output)

                return render

            @_dq_view
            def run_personal_ai(
                question,
                history,
                state
            ):

                start = time.perf_counter()

                question = str(question or "").strip()

                history = list(history or [])

                if not question:

                    raise gr.Error(
                        "Please enter a question."
                    )

                try:

                    memory = ConversationMemory(state)

                    agent = get_agent()

                    engine = PersonalizationEngine(

                        memory=memory,

                        restaurants=agent.tools.restaurants
                    )

                    learned = engine.learn_preferences(
                        question
                    )

                    followup = memory.process_followup(
                        _dq_compare(question)
                    )

                    evidence = {}

                    execution = {}

                    plan = {}

                    records = []

                    # ------------------------------------------------
                    # MEMORY FOLLOW-UP
                    # ------------------------------------------------

                    if followup:

                        answer = followup["answer"]

                        mode = followup["mode"]

                        records = memory.get_restaurants()

                        execution = {

                            "Mode": mode,

                            "Intent": followup["intent"],

                            "Memory Retrieval Seconds": (
                                followup["latency"]
                            )
                        }

                        if followup.get("recipe_query"):

                            recipe_result = (
                                agent.tools.search_recipes(

                                    followup["recipe_query"],

                                    top_k=3
                                )
                            )

                            recipes = recipe_result.get(
                                "recipes",
                                []
                            )

                            evidence["recipes"] = recipes

                            answer = (
                                "## Related Recipes\n\n"
                            )

                            if recipes:

                                for item in recipes:

                                    answer += (

                                        f"- **{item['recipe_name']}** "

                                        f"(Recipe index "
                                        f"{item['source_index']})\n"
                                    )

                            else:

                                answer += (
                                    "No matching recipes found."
                                )

                            mode = "Memory + Recipe Retrieval"

                            execution["Recipes"] = recipes

                        memory.add_turn(

                            question=question,

                            answer=answer,

                            evidence=evidence
                        )

                    # ------------------------------------------------
                    # STANDALONE PROFILE UPDATE
                    # ------------------------------------------------

                    elif (
                        learned["updated"]
                        and not re.search(
                            r"\b(find|recommend|suggest|"
                            r"compare|show|search)\b",
                            question.lower()
                        )
                    ):

                        mode = "Preference Memory"

                        answer = (
                            "## Preferences Updated\n\n"
                        )

                        for key, value in (
                            learned["extracted"].items()
                        ):

                            label = key.replace(
                                "_",
                                " "
                            ).title()

                            answer += (
                                f"- **{label}:** {value}\n"
                            )

                        records = memory.get_restaurants()

                        execution = learned

                        memory.add_turn(
                            question,
                            answer
                        )

                    # ------------------------------------------------
                    # FRESH AGENT SEARCH
                    # ------------------------------------------------

                    else:

                        plan, planner_mode = (
                            agent.create_plan(question)
                        )

                        requested_k = int(
                            plan.get("top_k", 5)
                        )

                        search_plan = dict(plan)

                        if "restaurant_search" in plan["tools"]:

                            search_plan["top_k"] = min(
                                20,
                                max(requested_k * 3, 10)
                            )

                        evidence, tool_log = (
                            agent.execute_tools(search_plan)
                        )

                        retrieved = evidence.get(
                            "restaurants",
                            []
                        )

                        if "restaurants" in evidence:

                            preferences = (
                                engine.get_preferences()
                            )

                            # Explicit request overrides preferences

                            if plan.get("cuisine"):

                                preferences["cuisine"] = None

                            if plan.get("location"):

                                preferences["location"] = None

                            if plan.get("max_price") is not None:

                                preferences["max_price"] = None

                            if plan.get("min_rating", 0) > 0:

                                preferences["min_rating"] = None

                            records = engine.rerank(

                                retrieved,

                                top_k=requested_k,

                                preferences=preferences
                            )

                            evidence["restaurants"] = records

                            if "restaurant_comparison" in plan["tools"]:

                                evidence["comparison"] = (
                                    agent.tools.compare_restaurants(
                                        records
                                    )
                                )

                            validation = (
                                agent.tools.validate_results(

                                    records,

                                    cuisine=plan.get("cuisine"),

                                    location=plan.get("location"),

                                    min_rating=plan.get(
                                        "min_rating",
                                        0
                                    ),

                                    max_price=plan.get(
                                        "max_price"
                                    ),

                                    strict_rating=plan.get(
                                        "strict_rating",
                                        False
                                    )
                                )
                            )

                            evidence["validation"] = {

                                "verified_count": (
                                    validation["verified_count"]
                                ),

                                "rejected_count": (
                                    validation["rejected_count"]
                                ),

                                "constraint_compliance": (
                                    validation[
                                        "constraint_compliance"
                                    ]
                                )
                            }

                            evidence["personalized_ranking"] = [

                                {

                                    "name": record.get("name"),

                                    "rank": record.get(
                                        "personalized_rank"
                                    ),

                                    "score": record.get(
                                        "personalization_score"
                                    ),

                                    "reasons": record.get(
                                        "personalization_reasons"
                                    )
                                }

                                for record in records
                            ]

                        answer, generator_mode = (
                            agent.generate_response(

                                question,

                                plan,

                                evidence
                            )
                        )

                        mode = "Personalized Agent"

                        execution = {

                            "Planner": planner_mode,

                            "Generator": generator_mode,

                            "Execution Plan": plan,

                            "Tool History": tool_log,

                            "Candidate Count": len(retrieved),

                            "Final Count": len(records),

                            "Validation": evidence.get(
                                "validation",
                                {}
                            )
                        }

                        memory.add_turn(

                            question=question,

                            answer=answer,

                            plan=plan,

                            evidence=evidence
                        )

                    # ------------------------------------------------
                    # CHAT HISTORY
                    # ------------------------------------------------

                    history.append({

                        "role": "user",

                        "content": question
                    })

                    history.append({

                        "role": "assistant",

                        "content": answer
                    })

                    history = history[-20:]

                    rows = []

                    explanations = []

                    for i, record in enumerate(
                        records,
                        start=1
                    ):

                        rows.append([

                            record.get("original_rank", i),

                            record.get("personalized_rank", i),

                            record.get("name"),

                            record.get("location"),

                            record.get("cuisine"),

                            record.get("rating"),

                            record.get("price_range"),

                            record.get(
                                "personalization_score"
                            )
                        ])

                        explanations.append({

                            "Restaurant": record.get("name"),

                            "Source ID": record.get("id"),

                            "Score": record.get(
                                "personalization_score"
                            ),

                            "Reasons": record.get(
                                "personalization_reasons",
                                []
                            ),

                            "Components": record.get(
                                "personalization_components",
                                {}
                            )
                        })

                    table = pd.DataFrame(

                        rows,

                        columns=personal_columns
                    )

                    score_plot, rank_plot = (
                        personal_charts(records)
                    )

                    elapsed = round(
                        time.perf_counter() - start,
                        4
                    )

                    execution["Total Seconds"] = elapsed

                    selected = (
                        memory.get_selected_restaurant()
                    )

                    selected_name = (

                        selected.get("name")

                        if selected

                        else "None"
                    )

                    status = (

                        f"{mode} | "

                        f"Turn: {memory.statistics()['Conversation Turns']} | "

                        f"Selected: {selected_name} | "

                        f"Elapsed: {elapsed}s"
                    )

                    prefs = memory.get_preferences()

                    return (

                        history,

                        "",

                        memory.export(),

                        status,

                        personal_cards(memory),

                        engine.profile_summary(),

                        table,

                        score_plot,

                        rank_plot,

                        explanations,

                        memory.statistics(),

                        execution,

                        prefs.get("cuisine") or "",

                        prefs.get("location") or "",

                        str(prefs["max_price"])
                        if prefs.get("max_price")
                        else "No preference",

                        prefs.get("min_rating") or 0
                    )

                except Exception as error:

                    traceback.print_exc()

                    raise gr.Error(

                        f"Personal AI error: "
                        f"{type(error).__name__}. "
                        "Check the terminal."
                    )

            # ========================================================
            # RESET ALL MEMORY
            # ========================================================

            def clear_personal_ai():

                memory = ConversationMemory()

                engine = PersonalizationEngine(
                    memory=memory
                )

                return (

                    [],

                    "",

                    memory.export(),

                    "All session memory cleared.",

                    personal_cards(memory),

                    engine.profile_summary(),

                    pd.DataFrame(
                        columns=personal_columns
                    ),

                    None,

                    None,

                    [],

                    memory.statistics(),

                    {},

                    "",

                    "",

                    "No preference",

                    0
                )

            personal_outputs = [

                personal_chat,

                personal_question,

                personal_state,

                personal_status,

                personal_metrics,

                personal_profile,

                personal_table,

                personal_score_plot,

                personal_rank_plot,

                personal_explanations,

                personal_memory_view,

                personal_execution,

                personal_cuisine,

                personal_location,

                personal_budget,

                personal_rating
            ]


            # ============================================================
            # PHASE 7 - MONITORING, FEEDBACK AND EXPLAINABILITY
            # ============================================================

            from monitoring_engine import MonitoringEngine
            from feedback_engine import FeedbackEngine
            from explainability_engine import ExplainabilityEngine

            import time
            import traceback
            import plotly.graph_objects as go

            monitor_state = gr.State({})
            feedback_state = gr.State({})
            response_state = gr.State(None)
            explanation_state = gr.State({})


            def phase7_cards(monitor_data, feedback_data):

                performance = MonitoringEngine(
                    monitor_data
                ).summary()

                feedback = FeedbackEngine(
                    feedback_data
                ).summary()

                success = performance["Success Rate (%)"]

                satisfaction = feedback["Satisfaction Rate (%)"]

                rating = feedback["Average Rating"]

                metrics = [

                    (
                        "Total Requests",
                        performance["Total Requests"],
                        "#2dd4bf"
                    ),

                    (
                        "Success Rate",
                        f"{success}%" if success is not None else "N/A",
                        "#4ade80"
                    ),

                    (
                        "Average Latency",
                        f'{performance["Average Latency (s)"]:.3f}s',
                        "#38bdf8"
                    ),

                    (
                        "P95 Latency",
                        f'{performance["P95 Latency (s)"]:.3f}s',
                        "#a78bfa"
                    ),

                    (
                        "Satisfaction",
                        f"{satisfaction}%" if satisfaction is not None else "N/A",
                        "#fbbf24"
                    ),

                    (
                        "Average Rating",
                        f"{rating}/5" if rating is not None else "N/A",
                        "#fb7185"
                    )
                ]

                output = """
                <div style="
                    display:grid;
                    grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
                    gap:14px;
                    margin:16px 0;">
                """

                for label, value, color in metrics:

                    output += f"""
                    <div style="
                        padding:22px;
                        border:1px solid #334155;
                        background:#111827;
                        border-radius:18px;">

                        <div style="
                            color:#94a3b8;
                            font-size:14px;">
                            {label}
                        </div>

                        <div style="
                            color:{color};
                            font-size:29px;
                            font-weight:700;
                            margin-top:10px;">
                            {value}
                        </div>

                    </div>
                    """

                return output + "</div>"


            def phase7_style(fig, title):

                fig.update_layout(
                    title=title,
                    template="plotly_dark",
                    paper_bgcolor="#111827",
                    plot_bgcolor="#111827",
                    font_color="#e2e8f0",
                    height=380,
                    margin=dict(l=45, r=30, t=65, b=60)
                )

                return fig


            def phase7_latency(data):

                monitor = MonitoringEngine(data)

                history = monitor.latency_history()

                fig = go.Figure()

                fig.add_trace(

                    go.Scatter(
                        x=[item["Request"] for item in history],
                        y=[item["Latency"] for item in history],
                        mode="lines+markers",
                        line=dict(color="#2dd4bf", width=3),
                        marker=dict(size=8),
                        fill="tozeroy",
                        fillcolor="rgba(45,212,191,0.12)",
                        name="Latency"
                    )
                )

                fig.update_xaxes(title="Request Number")

                fig.update_yaxes(title="Seconds")

                return phase7_style(
                    fig,
                    "Response Latency"
                )


            def phase7_tools(data):

                usage = MonitoringEngine(data).tool_usage()

                fig = go.Figure()

                fig.add_trace(

                    go.Bar(
                        x=list(usage.keys()),
                        y=list(usage.values()),
                        marker_color="#a78bfa",
                        text=list(usage.values()),
                        textposition="auto"
                    )
                )

                fig.update_yaxes(
                    title="Executions",
                    dtick=1
                )

                return phase7_style(
                    fig,
                    "Agent Tool Usage"
                )


            def phase7_ratings(data):

                distribution = FeedbackEngine(
                    data
                ).rating_distribution()

                fig = go.Figure()

                fig.add_trace(

                    go.Bar(
                        x=list(distribution.keys()),
                        y=list(distribution.values()),
                        marker_color=[
                            "#ef4444",
                            "#fb923c",
                            "#facc15",
                            "#34d399",
                            "#10b981"
                        ],
                        text=list(distribution.values()),
                        textposition="auto"
                    )
                )

                fig.update_yaxes(
                    title="Feedback Count",
                    dtick=1
                )

                return phase7_style(
                    fig,
                    "User Rating Distribution"
                )


            def phase7_contributions(report):

                fig = go.Figure()

                explanations = report.get(
                    "Explanations",
                    []
                )

                factors = [
                    "Relevance",
                    "Cuisine",
                    "Location",
                    "Budget",
                    "Rating"
                ]

                colors = [
                    "#2dd4bf",
                    "#a78bfa",
                    "#38bdf8",
                    "#fbbf24",
                    "#fb7185"
                ]

                labels = [

                    f'{i}. {item["Restaurant"]} — {item["Location"]}'

                    for i, item in enumerate(
                        explanations,
                        start=1
                    )
                ]

                for factor, color in zip(factors, colors):

                    values = []

                    for item in explanations:

                        components = {

                            part["Factor"]: part["Contribution"]

                            for part in item["Factor Breakdown"]
                        }

                        values.append(
                            components.get(factor, 0)
                        )

                    fig.add_trace(

                        go.Bar(
                            name=factor,
                            x=values,
                            y=labels,
                            orientation="h",
                            marker_color=color
                        )
                    )

                fig.update_layout(
                    barmode="stack",
                    legend=dict(
                        orientation="h",
                        y=-0.25
                    )
                )

                fig.update_xaxes(
                    title="Contribution to Preference Score",
                    range=[0, 100]
                )

                fig.update_yaxes(
                    autorange="reversed",
                    automargin=True
                )

                return phase7_style(
                    fig,
                    "Recommendation Score Breakdown"
                )


            def build_explanation_records(output):

                table = output[6]

                evidence = output[9] or []

                records = []

                if not isinstance(table, pd.DataFrame):
                    return records

                rows = table.to_dict("records")

                for index, row in enumerate(rows):

                    item = (
                        evidence[index]
                        if index < len(evidence)
                        else {}
                    )

                    score = item.get("Score")

                    if score is not None and pd.isna(score):
                        score = None

                    records.append({

                        "id": item.get("Source ID"),

                        "name": row.get("Restaurant"),

                        "location": row.get("Location"),

                        "cuisine": row.get("Cuisine"),

                        "rating": row.get("Rating"),

                        "price_range": row.get("Price Tier"),

                        "original_rank": row.get("Original Rank"),

                        "personalized_rank": row.get("Personal Rank"),

                        "personalization_score": score,

                        "personalization_components": (
                            item.get("Components") or {}
                        ),

                        "personalization_reasons": (
                            item.get("Reasons") or []
                        )
                    })

                return records


            def run_phase7(
                question,
                history,
                state,
                monitoring,
                feedback
            ):

                if not str(question or "").strip():
                    raise gr.Error("Please enter a question.")

                start_time = time.perf_counter()

                monitor = MonitoringEngine(monitoring)

                try:

                    output = run_personal_ai(
                        question,
                        history,
                        state
                    )

                except Exception as error:

                    traceback.print_exc()

                    monitor.record(
                        mode="Personal AI",
                        latency=time.perf_counter() - start_time,
                        success=False,
                        error_type=type(error).__name__
                    )

                    return (

                        *[gr.skip() for _ in personal_outputs],

                        monitor.export(),

                        None,

                        {},

                        phase7_cards(
                            monitor.export(),
                            feedback
                        ),

                        phase7_latency(monitor.export()),

                        phase7_tools(monitor.export()),

                        monitor.summary(),

                        phase7_contributions({}),

                        {},

                        "Request failed. Check the terminal.",

                        None,

                        None,

                        ""
                    )

                elapsed = time.perf_counter() - start_time

                execution = output[11] or {}

                records = build_explanation_records(output)

                tool_history = execution.get(
                    "Tool History",
                    []
                )

                recipes = execution.get("Recipes", [])

                if not isinstance(recipes, list):
                    recipes = []

                mode = str(output[3]).split("|")[0].strip()

                event = monitor.record(
                    mode=mode,
                    latency=elapsed,
                    success=True,
                    tools=tool_history,
                    restaurants=len(records),
                    recipes=len(recipes)
                )

                explainer = ExplainabilityEngine()

                report = explainer.report(records)

                monitor_data = monitor.export()

                return (

                    *output,

                    monitor_data,

                    {
                        "id": event["event_id"],
                        "mode": mode
                    },

                    report,

                    phase7_cards(
                        monitor_data,
                        feedback
                    ),

                    phase7_latency(monitor_data),

                    phase7_tools(monitor_data),

                    monitor.summary(),

                    phase7_contributions(report),

                    report,

                    "Response ready. You can rate this answer.",

                    None,

                    None,

                    ""
                )


            def submit_phase7_feedback(
                response,
                helpful,
                rating,
                comment,
                feedback,
                monitoring
            ):

                if not response:
                    raise gr.Error("Ask a question first.")

                if helpful not in ["Helpful", "Not Helpful"]:
                    raise gr.Error("Choose a feedback option.")

                if rating is None:
                    raise gr.Error("Choose a star rating.")

                engine = FeedbackEngine(feedback)

                result = engine.submit(
                    response_id=response["id"],
                    helpful=helpful == "Helpful",
                    rating=int(rating),
                    comment=comment,
                    mode=response["mode"]
                )

                data = engine.export()

                return (

                    data,

                    result["status"] + " successfully.",

                    phase7_cards(
                        monitoring,
                        data
                    ),

                    phase7_ratings(data),

                    engine.report()
                )


            def download_phase7_reports(
                monitoring,
                feedback
            ):

                monitor_file = MonitoringEngine(
                    monitoring
                ).save_report()

                feedback_file = FeedbackEngine(
                    feedback
                ).save_report()

                return monitor_file, feedback_file


            def clear_phase7():

                return (

                    *clear_personal_ai(),

                    {},

                    None,

                    {},

                    phase7_cards({}, {}),

                    phase7_latency({}),

                    phase7_tools({}),

                    MonitoringEngine().summary(),

                    phase7_contributions({}),

                    {},

                    "Session cleared.",

                    None,

                    None,

                    "",

                    {},

                    phase7_ratings({}),

                    FeedbackEngine().report(),

                    None,

                    None
                )


            # ============================================================
            # PHASE 7 - USER INTERFACE
            # ============================================================

            gr.Markdown("---")

            gr.HTML("""
            <div style="
                background:linear-gradient(
                    120deg,
                    #172554,
                    #312e81,
                    #0f766e
                );
                padding:30px;
                border-radius:22px;
                border:1px solid #475569;">

                <div style="
                    color:#99f6e4;
                    font-size:13px;
                    letter-spacing:3px;">

                    EXPLAINABILITY · FEEDBACK · MONITORING

                </div>

                <h1 style="
                    color:white;
                    font-size:34px;
                    margin:12px 0;">

                    AI Performance & Insights

                </h1>

                <p style="
                    color:#e2e8f0;
                    font-size:16px;">

                    Review recommendation factors, monitor response
                    performance and evaluate your dining assistant.

                </p>

            </div>
            """)

            phase7_metrics = gr.HTML(
                value=phase7_cards({}, {})
            )

            gr.Markdown("## Rate Your AI Response")

            with gr.Row():

                phase7_helpful = gr.Radio(

                    choices=[
                        "Helpful",
                        "Not Helpful"
                    ],

                    label="Was this answer helpful?"
                )

                phase7_rating = gr.Radio(

                    choices=[
                        "1",
                        "2",
                        "3",
                        "4",
                        "5"
                    ],

                    label="Star Rating"
                )

            phase7_comment = gr.Textbox(

                label="Feedback Comments",

                placeholder="What could be improved?",

                lines=2,

                max_lines=5
            )

            phase7_submit = gr.Button(

                "Submit Feedback",

                variant="primary"
            )

            phase7_status = gr.Textbox(

                label="Feedback Status",

                interactive=False,

                value="Ask a question to enable feedback."
            )

            gr.Markdown("## Explainable Recommendations")

            gr.Markdown(
                "Each contribution represents part of the weighted "
                "preference score. Scores do not measure AI accuracy."
            )

            phase7_xai_plot = gr.Plot(
                label="Factor Contributions",
                value=phase7_contributions({})
            )

            with gr.Accordion(
                "Detailed Recommendation Evidence",
                open=False
            ):

                phase7_xai_json = gr.JSON(
                    label="Explainability Report"
                )

            gr.Markdown("## Performance Monitoring")

            gr.Markdown(
                "Metrics cover the latest 500 Personal AI requests "
                "in this session. Success indicates completed execution."
            )

            with gr.Row():

                phase7_latency_plot = gr.Plot(

                    value=phase7_latency({}),

                    label="Response Latency"
                )

                phase7_tools_plot = gr.Plot(

                    value=phase7_tools({}),

                    label="Tool Analytics"
                )

            with gr.Row():

                phase7_rating_plot = gr.Plot(

                    value=phase7_ratings({}),

                    label="User Ratings"
                )

                phase7_monitor_json = gr.JSON(

                    value=MonitoringEngine().summary(),

                    label="Performance Metrics"
                )

            with gr.Accordion(
                "Feedback Analytics",
                open=False
            ):

                phase7_feedback_json = gr.JSON(

                    value=FeedbackEngine().report(),

                    label="Feedback Summary"
                )

            gr.Markdown("## Export Analytics")

            phase7_download = gr.Button(
                "Generate Performance Reports"
            )

            with gr.Row():

                phase7_monitor_file = gr.File(
                    label="Monitoring Report"
                )

                phase7_feedback_file = gr.File(
                    label="Feedback Report"
                )


            phase7_outputs = personal_outputs + [

                monitor_state,

                response_state,

                explanation_state,

                phase7_metrics,

                phase7_latency_plot,

                phase7_tools_plot,

                phase7_monitor_json,

                phase7_xai_plot,

                phase7_xai_json,

                phase7_status,

                phase7_helpful,

                phase7_rating,

                phase7_comment
            ]


            personal_submit.click(

                fn=run_phase7,

                inputs=[

                    personal_question,

                    personal_chat,

                    personal_state,

                    monitor_state,

                    feedback_state
                ],

                outputs=phase7_outputs,

                concurrency_id="phase7_personal",

                concurrency_limit=1
            )


            phase7_submit.click(

                fn=submit_phase7_feedback,

                inputs=[

                    response_state,

                    phase7_helpful,

                    phase7_rating,

                    phase7_comment,

                    feedback_state,

                    monitor_state
                ],

                outputs=[

                    feedback_state,

                    phase7_status,

                    phase7_metrics,

                    phase7_rating_plot,

                    phase7_feedback_json
                ],

                concurrency_id="phase7_personal",

                concurrency_limit=1
            )


            phase7_download.click(

                fn=download_phase7_reports,

                inputs=[
                    monitor_state,
                    feedback_state
                ],

                outputs=[
                    phase7_monitor_file,
                    phase7_feedback_file
                ],

                concurrency_id="phase7_personal",

                concurrency_limit=1
            )


            personal_clear.click(

                fn=clear_phase7,

                inputs=[],

                outputs=phase7_outputs + [

                    feedback_state,

                    phase7_rating_plot,

                    phase7_feedback_json,

                    phase7_monitor_file,

                    phase7_feedback_file
                ],

                concurrency_id="phase7_personal",

                concurrency_limit=1
            )


        with gr.Tab("🤖 Agentic Assistant"):

            from agent_engine import run_agent

            import plotly.graph_objects as go
            import pandas as pd
            import html
            import traceback

            gr.HTML("""
            <div style="
                background:linear-gradient(
                    125deg,
                    #0f172a,
                    #312e81,
                    #0f766e
                );
                padding:38px;
                border-radius:24px;
                border:1px solid #475569;
                margin-bottom:22px;">

                <div style="
                    color:#99f6e4;
                    font-size:13px;
                    letter-spacing:3px;
                    font-weight:600;">

                    AGENTIC AI · TOOL ORCHESTRATION · RAG

                </div>

                <h1 style="
                    color:white;
                    font-size:40px;
                    margin:16px 0;">

                    DineIQ AI Assistant

                </h1>

                <p style="
                    font-size:17px;
                    color:#dbeafe;
                    line-height:1.7;">

                    Discover restaurants, compare dining experiences,
                    explore recipes and analyze culinary data through
                    intelligent multi-tool execution.

                </p>

            </div>
            """)

            # ========================================================
            # PERFORMANCE CARDS
            # ========================================================

            def agent_metric_cards(metrics):

                compliance = metrics.get(
                    "Constraint Compliance"
                )

                compliance_text = (
                    f"{compliance:.1f}%"
                    if isinstance(compliance, (int, float))
                    else "N/A"
                )

                cards = [

                    (
                        "Tools Executed",
                        metrics.get("Tools Executed", 0),
                        "#5eead4"
                    ),

                    (
                        "Restaurants",
                        metrics.get(
                            "Restaurants Retrieved",
                            0
                        ),
                        "#a78bfa"
                    ),

                    (
                        "Recipes",
                        metrics.get("Recipes Retrieved", 0),
                        "#fbbf24"
                    ),

                    (
                        "Execution Time",
                        str(
                            metrics.get("Total Seconds", 0)
                        ) + " s",
                        "#38bdf8"
                    ),

                    (
                        "Compliance",
                        compliance_text,
                        "#4ade80"
                    )
                ]

                output = """
                <div style="
                    display:grid;
                    grid-template-columns:
                    repeat(auto-fit,minmax(150px,1fr));
                    gap:14px;
                    margin:12px 0;">
                """

                for label, value, color in cards:

                    output += f"""
                    <div style="
                        background:#111827;
                        border:1px solid #334155;
                        border-radius:18px;
                        padding:22px;">

                        <div style="
                            color:#94a3b8;
                            font-size:14px;">

                            {html.escape(str(label))}

                        </div>

                        <div style="
                            color:{color};
                            font-size:29px;
                            font-weight:700;
                            margin-top:10px;">

                            {html.escape(str(value))}

                        </div>

                    </div>
                    """

                output += "</div>"

                return output

            # ========================================================
            # EXECUTION VISUALIZATION
            # ========================================================

            def agent_execution_plot(log, performance):

                names = ["AI Planning"]

                durations = [
                    performance.get(
                        "Planning Seconds",
                        0
                    )
                ]

                colors = ["#a78bfa"]

                for item in log:

                    names.append(
                        item.get("Tool", "Tool")
                    )

                    durations.append(
                        item.get("Latency (seconds)", 0)
                    )

                    if item.get("Status") == "Failed":
                        colors.append("#f87171")
                    else:
                        colors.append("#2dd4bf")

                names.append("Response Generation")

                durations.append(
                    performance.get(
                        "Generation Seconds",
                        0
                    )
                )

                colors.append("#38bdf8")

                fig = go.Figure()

                fig.add_trace(

                    go.Bar(

                        x=durations,

                        y=names,

                        orientation="h",

                        marker_color=colors,

                        text=[
                            f"{value:.3f}s"
                            for value in durations
                        ],

                        textposition="auto"
                    )
                )

                fig.update_layout(

                    title="Agent Execution Time by Stage",

                    template="plotly_dark",

                    paper_bgcolor="#111827",

                    plot_bgcolor="#111827",

                    height=390,

                    xaxis_title="Execution Time (seconds)",

                    yaxis=dict(
                        autorange="reversed",
                        automargin=True
                    ),

                    font=dict(
                        color="#e2e8f0"
                    ),

                    margin=dict(
                        l=35,
                        r=35,
                        t=70,
                        b=50
                    )
                )

                return fig

            # ========================================================
            # RESTAURANT COMPARISON
            # ========================================================

            agent_columns = [
                "Source ID",
                "Restaurant",
                "Location",
                "Cuisine",
                "Rating",
                "Price Tier",
                "Signature Dishes",
                "Atmosphere"
            ]

            def agent_text(value):

                if value is None:
                    return "N/A"

                if isinstance(value, list):

                    return (
                        ", ".join(
                            str(item)
                            for item in value
                        )
                        or "N/A"
                    )

                return str(value)

            def agent_restaurant_table(evidence):

                rows = []

                for record in evidence.get(
                    "restaurants",
                    []
                ):

                    rows.append([

                        record.get("id"),

                        record.get("name"),

                        record.get("location"),

                        record.get("cuisine"),

                        record.get("rating"),

                        record.get("price_range"),

                        agent_text(
                            record.get("signature_dishes")
                        ),

                        agent_text(
                            record.get("atmosphere")
                        )
                    ])

                return pd.DataFrame(
                    rows,
                    columns=agent_columns
                )

            # ========================================================
            # RECIPE CARDS
            # ========================================================

            def agent_recipe_cards(evidence):

                recipes = evidence.get(
                    "recipes",
                    []
                )

                if not recipes:

                    return """
                    <div style="
                        padding:20px;
                        color:#94a3b8;">
                        No recipes retrieved for this request.
                    </div>
                    """

                output = """
                <div style="
                    display:grid;
                    grid-template-columns:
                    repeat(auto-fit,minmax(230px,1fr));
                    gap:16px;">
                """

                for recipe in recipes:

                    name = html.escape(
                        str(
                            recipe.get(
                                "recipe_name",
                                "Recipe"
                            )
                        )
                    )

                    similarity = recipe.get(
                        "similarity",
                        0
                    )

                    source_id = html.escape(
                        str(
                            recipe.get(
                                "source_index",
                                "N/A"
                            )
                        )
                    )

                    output += f"""
                    <div style="
                        background:#111827;
                        padding:22px;
                        border:1px solid #334155;
                        border-radius:18px;">

                        <div style="
                            color:#5eead4;
                            font-size:13px;
                            font-weight:600;">

                            RETRIEVED RECIPE

                        </div>

                        <h3 style="
                            color:#f8fafc;
                            margin:14px 0;">

                            {name}

                        </h3>

                        <p style="color:#cbd5e1;">
                            TF-IDF similarity: {similarity:.4f}
                        </p>

                        <p style="color:#94a3b8;">
                            Recipe index: {source_id}
                        </p>

                    </div>
                    """

                return output + "</div>"

            # ========================================================
            # MAIN INTERFACE
            # ========================================================

            agent_metrics = gr.HTML(
                value=agent_metric_cards({})
            )

            gr.Markdown("## 💬 Ask DineIQ")

            agent_chat = gr.Chatbot(
                type="messages",
                label="DineIQ Assistant",
                height=420,
                latex_delimiters=[]
            )

            agent_question = gr.Textbox(

                label="What would you like to discover?",

                placeholder=(
                    "Compare Japanese restaurants, explore "
                    "recipes or analyze restaurant data..."
                ),

                lines=3
            )

            with gr.Row():

                agent_submit = gr.Button(
                    "✨ Ask AI Agent",
                    variant="primary"
                )

                agent_clear = gr.Button(
                    "Clear Conversation"
                )

            agent_status = gr.Textbox(

                label="Agent Status",

                value="Ready to receive your question",

                interactive=False
            )

            gr.Markdown(
                "*Each question is processed independently. "
                "Previous messages remain visible during this session.*"
            )

            gr.Examples(

                examples=[

                    [
                        "Find three Japanese restaurants rated "
                        "above 4.5 with a peaceful atmosphere. "
                        "Compare their prices and signature dishes "
                        "and suggest a similar recipe."
                    ],

                    [
                        "How many restaurants are available in "
                        "the database? What is the average rating?"
                    ],

                    [
                        "Recommend five Mexican restaurants "
                        "rated at least 4.0."
                    ],

                    [
                        "Find seafood restaurants and compare "
                        "their ratings and dining atmosphere."
                    ],

                    [
                        "Suggest recipes using chicken and rice."
                    ],

                    [
                        "How many restaurants are located in Pasadena?"
                    ]
                ],

                inputs=agent_question
            )

            gr.Markdown("---")

            gr.Markdown("## 🍽️ Restaurant Comparison")

            agent_comparison = gr.Dataframe(

                value=pd.DataFrame(
                    columns=agent_columns
                ),

                interactive=False,

                label="Retrieved Restaurant Records"
            )

            gr.Markdown("## 🥗 Recipe Recommendations")

            agent_recipes = gr.HTML(
                value=agent_recipe_cards({})
            )

            gr.Markdown("---")

            gr.Markdown("## ⚙️ Agent Execution Monitor")

            with gr.Row():

                with gr.Column():

                    agent_plot = gr.Plot(
                        label="Execution Performance"
                    )

                with gr.Column():

                    agent_log = gr.Dataframe(

                        headers=[
                            "Tool",
                            "Status",
                            "Latency (seconds)"
                        ],

                        interactive=False,

                        label="Tool Execution History"
                    )

            with gr.Accordion(
                "🧠 AI Execution Plan",
                open=False
            ):

                agent_plan = gr.JSON(
                    label="Selected Tools and Parameters"
                )

            with gr.Accordion(
                "🛡️ Constraint Validation",
                open=False
            ):

                agent_validation = gr.JSON(
                    label="Validation Results"
                )

            with gr.Accordion(
                "📊 Database Analytics",
                open=False
            ):

                agent_analytics = gr.JSON(
                    label="Analytics Results"
                )

            with gr.Accordion(
                "🔍 Retrieved Evidence",
                open=False
            ):

                agent_evidence = gr.JSON(
                    label="Source Records"
                )

            with gr.Accordion(
                "⏱️ Detailed Performance Metrics",
                open=False
            ):

                agent_performance = gr.JSON(
                    label="Performance Statistics"
                )

            # ========================================================
            # AGENT CALLBACK
            # ========================================================

            def execute_dineiq_agent(question, history):

                history = list(history or [])

                question = str(question or "").strip()

                if not question:

                    raise gr.Error(
                        "Please enter a question."
                    )

                try:

                    result = run_agent(question)

                    answer = result.get(
                        "answer",
                        "No response generated."
                    )

                    plan = result.get(
                        "plan",
                        {}
                    )

                    evidence = result.get(
                        "evidence",
                        {}
                    )

                    performance = result.get(
                        "performance",
                        {}
                    )

                    log = result.get(
                        "execution_log",
                        []
                    )

                    history.append({

                        "role": "user",

                        "content": question
                    })

                    history.append({

                        "role": "assistant",

                        "content": str(answer)
                    })

                    metrics = agent_metric_cards(
                        performance
                    )

                    comparison = agent_restaurant_table(
                        evidence
                    )

                    recipes = agent_recipe_cards(
                        evidence
                    )

                    chart = agent_execution_plot(
                        log,
                        performance
                    )

                    log_table = pd.DataFrame(

                        log,

                        columns=[
                            "Tool",
                            "Status",
                            "Latency (seconds)"
                        ]
                    )

                    failed = any(
                        item.get("Status") == "Failed"
                        for item in log
                    )

                    state = (
                        "Completed with tool errors"
                        if failed
                        else "Execution completed"
                    )

                    status = (

                        f"{state} | "

                        f"Planner: "
                        f"{performance.get('Planner', 'N/A')} | "

                        f"Generator: "
                        f"{performance.get('Response Generator', 'N/A')} | "

                        f"Tools: "
                        f"{performance.get('Tools Executed', 0)} | "

                        f"Latency: "
                        f"{performance.get('Total Seconds', 0)}s"
                    )

                    return (

                        history,

                        "",

                        status,

                        metrics,

                        comparison,

                        recipes,

                        chart,

                        log_table,

                        plan,

                        evidence.get(
                            "validation",
                            {}
                        ),

                        evidence.get(
                            "analytics",
                            {}
                        ),

                        evidence,

                        performance
                    )

                except Exception as error:

                    traceback.print_exc()

                    raise gr.Error(

                        "Agent execution failed. "
                        f"Error type: {type(error).__name__}. "
                        "Check the terminal."
                    )

            # ========================================================
            # CLEAR INTERFACE
            # ========================================================

            def clear_dineiq_agent():

                return (

                    [],

                    "",

                    "Ready to receive your question",

                    agent_metric_cards({}),

                    pd.DataFrame(
                        columns=agent_columns
                    ),

                    agent_recipe_cards({}),

                    None,

                    pd.DataFrame(
                        columns=[
                            "Tool",
                            "Status",
                            "Latency (seconds)"
                        ]
                    ),

                    {},

                    {},

                    {},

                    {},

                    {}
                )

            # ========================================================
            # EVENT CONNECTIONS
            # ========================================================

            agent_outputs = [

                agent_chat,

                agent_question,

                agent_status,

                agent_metrics,

                agent_comparison,

                agent_recipes,

                agent_plot,

                agent_log,

                agent_plan,

                agent_validation,

                agent_analytics,

                agent_evidence,

                agent_performance
            ]

            agent_submit.click(

                fn=execute_dineiq_agent,

                inputs=[
                    agent_question,
                    agent_chat
                ],

                outputs=agent_outputs,

                concurrency_limit=1
            )

            agent_clear.click(

                fn=clear_dineiq_agent,

                inputs=[],

                outputs=agent_outputs
            )

        with gr.Tab("🤖 Ask DineIQ"):

            gr.HTML("""

            <div class="ai-hero">

                <div class="ai-badge">
                    RETRIEVAL-AUGMENTED GENERATION
                </div>

                <h1>Ask DineIQ</h1>

                <p>
                    Explore restaurants through natural
                    language questions and evidence-based
                    recommendations.
                </p>

            </div>

            """)

            with gr.Row():

                with gr.Column(scale=3):

                    question = gr.Textbox(
                        label="What would you like to explore?",
                        placeholder=(
                            "Find Japanese restaurants with "
                            "a beautiful dining atmosphere..."
                        ),
                        lines=5
                    )

                with gr.Column(scale=1):

                    top_k = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Retrieved Restaurants"
                    )

                    min_rating = gr.Slider(
                        minimum=0,
                        maximum=5,
                        value=0,
                        step=0.1,
                        label="Minimum Rating"
                    )


            with gr.Row():

                ask_button = gr.Button(
                    "✨ Ask DineIQ",
                    variant="primary",
                    size="lg"
                )

                clear_button = gr.Button(
                    "Clear",
                    size="lg"
                )


            ai_status = gr.Textbox(
                label="Assistant Status",
                value="Ready",
                interactive=False
            )


            gr.Markdown("## 💡 AI Recommendations")


            ai_response = gr.Markdown(
                latex_delimiters=[],
                value=(
                    "Enter a question to get restaurant "
                    "recommendations."
                ),
                elem_classes=["ai-response"]
            )


            with gr.Accordion(
                "📚 Retrieved Evidence & Similarity Scores",
                open=False
            ):

                evidence = gr.JSON(
                    label="Retrieved Source Records"
                )


            assistant_inputs = [
                question,
                top_k,
                min_rating
            ]

            assistant_outputs = [
                ai_response,
                evidence,
                ai_status
            ]


            ask_button.click(
                fn=run_ai_assistant,
                inputs=assistant_inputs,
                outputs=assistant_outputs
            )


            question.submit(
                fn=run_ai_assistant,
                inputs=assistant_inputs,
                outputs=assistant_outputs
            )


            clear_button.click(
                fn=clear_assistant,
                outputs=[
                    question,
                    ai_response,
                    evidence,
                    ai_status
                ]
            )


            gr.Markdown("### Suggested Questions")


            gr.Examples(

                examples=[

                    [
                        "Recommend Japanese restaurants "
                        "with ocean views."
                    ],

                    [
                        "Find romantic restaurants for "
                        "a special dinner."
                    ],

                    [
                        "Suggest affordable Italian restaurants."
                    ],

                    [
                        "Recommend restaurants serving "
                        "fresh seafood."
                    ],

                    [
                        "Find restaurants offering "
                        "vegetarian dining."
                    ],

                    [
                        "Suggest restaurants with "
                        "a peaceful atmosphere."
                    ],

                    [
                        "Recommend restaurants in Pasadena."
                    ]

                ],

                inputs=question
            )


        # ====================================================
        # TAB 3 - DISCOVER
        # ====================================================


        with gr.Tab("📸 AI Food Lens"):

            from vision_engine import analyze_food

            gr.HTML("""
            <div style="
                background:linear-gradient(135deg,#172554,#0f766e);
                padding:32px;
                border-radius:22px;
                margin-bottom:20px;
                border:1px solid #14b8a6;">
                <div style="
                    color:#5eead4;
                    font-size:13px;
                    letter-spacing:3px;">
                    MULTIMODAL ARTIFICIAL INTELLIGENCE
                </div>
                <h1 style="color:white;font-size:36px;">
                    📸 AI Food Lens
                </h1>
                <p style="color:#d1fae5;font-size:17px;">
                    Upload a food photograph to identify dishes,
                    explore ingredients and discover similar
                    restaurants and recipes.
                </p>
            </div>
            """)

            with gr.Row():

                with gr.Column(scale=1):

                    lens_image = gr.Image(
                        type="pil",
                        sources=["upload"],
                        label="Upload Food Image",
                        height=350
                    )

                    lens_question = gr.Textbox(
                        label="Ask about your food",
                        placeholder="What dish is this? What ingredients are visible?",
                        lines=3
                    )

                    lens_topk = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Restaurant Recommendations"
                    )

                    gr.Markdown(
                        "Uploaded photos are sent to IBM watsonx.ai for analysis."
                    )

                    with gr.Row():

                        lens_button = gr.Button(
                            "🔍 Analyze Food",
                            variant="primary"
                        )

                        lens_clear = gr.Button("Clear")

                with gr.Column(scale=1):

                    lens_status = gr.Textbox(
                        label="Analysis Status",
                        value="Waiting for image upload",
                        interactive=False
                    )

                    gr.Markdown("## 🧠 AI Food Analysis")

                    lens_analysis = gr.Markdown(
                        value="Upload a food image to begin.",
                        latex_delimiters=[]
                    )

            gr.Markdown("---")

            gr.Markdown("## 🍽️ Similar Restaurants")

            lens_restaurants = gr.Markdown(
                value="Restaurant matches will appear here.",
                latex_delimiters=[]
            )

            gr.Markdown("## 🥗 Similar Recipes")

            lens_recipes = gr.JSON(
                label="Retrieved Recipe Evidence"
            )

            gr.Markdown(
                "*AI identification may be inaccurate. "
                "Restaurant matches indicate similarity and do not "
                "confirm menu availability or ingredients.*"
            )

            def run_food_lens(image, question, top_k):

                if image is None:
                    return (
                        "Please upload a food image.",
                        "",
                        [],
                        "Image required"
                    )

                try:
                    return analyze_food(
                        image,
                        question or "",
                        int(top_k)
                    )

                except Exception as error:
                    import traceback
                    traceback.print_exc()

                    return (
                        "Unable to complete image analysis.",
                        "",
                        [],
                        f"Analysis failed: {type(error).__name__}"
                    )

            lens_button.click(
                fn=run_food_lens,
                inputs=[
                    lens_image,
                    lens_question,
                    lens_topk
                ],
                outputs=[
                    lens_analysis,
                    lens_restaurants,
                    lens_recipes,
                    lens_status
                ]
            )

            lens_clear.click(
                fn=lambda: (
                    None,
                    "",
                    5,
                    "Upload a food image to begin.",
                    "",
                    [],
                    "Waiting for image upload"
                ),
                inputs=[],
                outputs=[
                    lens_image,
                    lens_question,
                    lens_topk,
                    lens_analysis,
                    lens_restaurants,
                    lens_recipes,
                    lens_status
                ]
            )


        with gr.Tab("🔬 Research Lab"):

            import plotly.graph_objects as go
            import pandas as pd
            from pathlib import Path
            from hybrid_engine import get_hybrid_engine

            research_dir = (
                Path(__file__).resolve().parent
                / "evaluation"
            )

            research_summary = pd.read_csv(
                research_dir / "benchmark_summary.csv"
            )

            research_details = pd.read_csv(
                research_dir / "benchmark_details.csv"
            )

            research_best = research_summary.loc[
                research_summary["NDCG@5"].idxmax()
            ]

            research_fastest = research_summary.loc[
                research_summary["Latency (ms)"].idxmin()
            ]

            research_count = research_details["Query"].nunique()

            gr.HTML("""
            <div style="
                background:linear-gradient(120deg,#172554,#312e81,#0f766e);
                padding:35px;
                border-radius:22px;
                border:1px solid #475569;
                margin-bottom:18px;">

                <div style="
                    color:#99f6e4;
                    font-size:13px;
                    letter-spacing:3px;">
                    EXPERIMENTAL AI RESEARCH
                </div>

                <h1 style="
                    color:white;
                    font-size:38px;
                    margin:14px 0;">
                    Retrieval Research Lab
                </h1>

                <p style="
                    color:#e2e8f0;
                    font-size:17px;">
                    Compare information retrieval algorithms,
                    investigate ranking quality and evaluate
                    computational performance.
                </p>

            </div>
            """)

            def research_card(label, value, color):

                return f"""
                <div style="
                    background:#111827;
                    padding:24px;
                    border-radius:18px;
                    border:1px solid #334155;
                    min-height:125px;">

                    <div style="
                        color:#94a3b8;
                        font-size:15px;">
                        {label}
                    </div>

                    <div style="
                        color:{color};
                        font-size:27px;
                        font-weight:700;
                        margin-top:12px;">
                        {value}
                    </div>

                </div>
                """

            with gr.Row():

                gr.HTML(
                    research_card(
                        "Algorithms",
                        len(research_summary),
                        "#5eead4"
                    )
                )

                gr.HTML(
                    research_card(
                        "Benchmark Queries",
                        research_count,
                        "#a78bfa"
                    )
                )

                gr.HTML(
                    research_card(
                        "Best NDCG@5",
                        f"{research_best['NDCG@5']:.4f}",
                        "#4ade80"
                    )
                )

                gr.HTML(
                    research_card(
                        "Best Ranking",
                        research_best["Algorithm"],
                        "#38bdf8"
                    )
                )

                gr.HTML(
                    research_card(
                        "Fastest Method",
                        research_fastest["Algorithm"],
                        "#fbbf24"
                    )
                )

            gr.Markdown(
                "### Experimental Performance Comparison"
            )

            gr.Dataframe(
                value=research_summary.round(4),
                interactive=False,
                label="Retrieval Benchmark"
            )

            gr.Markdown(
                "These measurements use automatically generated "
                "cuisine and location relevance labels. "
                "They measure metadata retrieval performance."
            )

            research_colors = [
                "#2dd4bf",
                "#818cf8",
                "#fbbf24",
                "#fb7185",
                "#38bdf8"
            ]

            def research_style(fig, title):

                fig.update_layout(
                    title=title,
                    template="plotly_dark",
                    paper_bgcolor="#111827",
                    plot_bgcolor="#111827",
                    font=dict(
                        color="#e2e8f0",
                        size=13
                    ),
                    height=430,
                    margin=dict(
                        l=45,
                        r=25,
                        t=75,
                        b=90
                    )
                )

                return fig

            def precision_recall_plot():

                fig = go.Figure()

                fig.add_trace(
                    go.Bar(
                        name="Precision@5",
                        x=research_summary["Algorithm"],
                        y=research_summary["Precision@5"],
                        marker_color="#2dd4bf"
                    )
                )

                fig.add_trace(
                    go.Bar(
                        name="Recall@5",
                        x=research_summary["Algorithm"],
                        y=research_summary["Recall@5"],
                        marker_color="#a78bfa"
                    )
                )

                fig.update_layout(
                    barmode="group",
                    yaxis=dict(range=[0, 1.05])
                )

                return research_style(
                    fig,
                    "Precision vs Recall"
                )

            def ndcg_plot():

                fig = go.Figure(
                    go.Bar(
                        x=research_summary["NDCG@5"],
                        y=research_summary["Algorithm"],
                        orientation="h",
                        marker_color=research_colors,
                        text=research_summary[
                            "NDCG@5"
                        ].round(4),
                        textposition="auto"
                    )
                )

                fig.update_yaxes(
                    autorange="reversed",
                    automargin=True
                )

                fig.update_xaxes(
                    range=[0, 1.05]
                )

                return research_style(
                    fig,
                    "Ranking Quality — NDCG@5"
                )

            def latency_plot():

                fig = go.Figure(
                    go.Bar(
                        x=research_summary["Algorithm"],
                        y=research_summary["Latency (ms)"],
                        marker_color=research_colors,
                        text=research_summary[
                            "Latency (ms)"
                        ].round(2),
                        textposition="auto"
                    )
                )

                fig.update_yaxes(
                    title="Milliseconds",
                    type="log"
                )

                return research_style(
                    fig,
                    "Search Latency — Log Scale"
                )

            def radar_plot():

                metrics = [
                    "Precision@5",
                    "Recall@5",
                    "NDCG@5",
                    "MRR@5"
                ]

                fig = go.Figure()

                for i, row in research_summary.iterrows():

                    values = [
                        float(row[metric])
                        for metric in metrics
                    ]

                    fig.add_trace(
                        go.Scatterpolar(
                            r=values + [values[0]],
                            theta=metrics + [metrics[0]],
                            name=row["Algorithm"],
                            line=dict(
                                color=research_colors[
                                    i % len(research_colors)
                                ],
                                width=2
                            ),
                            mode="lines+markers"
                        )
                    )

                fig.update_layout(
                    polar=dict(
                        bgcolor="#111827",
                        radialaxis=dict(
                            visible=True,
                            range=[0, 1]
                        )
                    ),
                    legend=dict(
                        orientation="h",
                        y=-0.2
                    )
                )

                return research_style(
                    fig,
                    "Multi-Metric Performance"
                )

            with gr.Row():

                gr.Plot(
                    value=precision_recall_plot(),
                    show_label=False
                )

                gr.Plot(
                    value=ndcg_plot(),
                    show_label=False
                )

            with gr.Row():

                gr.Plot(
                    value=radar_plot(),
                    show_label=False
                )

                gr.Plot(
                    value=latency_plot(),
                    show_label=False
                )

            gr.Markdown("---")

            gr.Markdown(
                "## 🧠 Live Hybrid Search"
            )

            gr.Markdown(
                "BM25 + FAISS + Reciprocal Rank Fusion "
                "+ Optional Cross-Encoder Reranking"
            )

            research_query = gr.Textbox(
                label="Natural Language Query",
                placeholder="Find a quiet Japanese restaurant...",
                lines=3
            )

            with gr.Row():

                research_k = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=5,
                    step=1,
                    label="Top K"
                )

                research_rating = gr.Slider(
                    minimum=0,
                    maximum=5,
                    value=0,
                    step=0.1,
                    label="Minimum Rating"
                )

                research_rerank = gr.Checkbox(
                    value=True,
                    label="Cross-Encoder Reranking"
                )

            research_button = gr.Button(
                "🚀 Run Hybrid Retrieval",
                variant="primary"
            )

            research_status = gr.Textbox(
                label="Execution Status",
                interactive=False
            )

            research_results = gr.Dataframe(
                headers=[
                    "Rank",
                    "Restaurant",
                    "Location",
                    "Cuisine",
                    "Rating",
                    "BM25",
                    "Semantic",
                    "RRF",
                    "Cross Encoder"
                ],
                interactive=False,
                label="Ranked Results"
            )

            with gr.Accordion(
                "🔍 Explainable Retrieval Evidence",
                open=True
            ):

                research_evidence = gr.JSON(
                    label="Matching Features"
                )

            with gr.Accordion(
                "⚙️ Retrieval Performance",
                open=False
            ):

                research_performance = gr.JSON(
                    label="Pipeline Statistics"
                )

            def run_research_search(
                query,
                k,
                rating,
                rerank
            ):

                if not query or not query.strip():

                    return (
                        "Enter a search query.",
                        [],
                        [],
                        {}
                    )

                try:

                    engine = get_hybrid_engine()

                    results, performance = engine.search(
                        query=query.strip(),
                        top_k=int(k),
                        min_rating=float(rating),
                        use_reranker=bool(rerank)
                    )

                    rows = []
                    evidence = []

                    for record in results:

                        rows.append([
                            record["Rank"],
                            record["Restaurant"],
                            record["Location"],
                            record["Cuisine"],
                            record["Rating"],
                            record["BM25 Score"],
                            record["Semantic Similarity"],
                            record["RRF Score"],
                            record["Cross Encoder Score"]
                        ])

                        evidence.append({
                            "Restaurant": record["Restaurant"],
                            "Source ID": record["Restaurant ID"],
                            "Evidence": record["Explanation"]
                        })

                    status = (
                        f"Retrieved {len(results)} restaurants | "
                        f"Latency: {performance['Latency Seconds']} s | "
                        f"Reranker: {performance['Cross Encoder']}"
                    )

                    return (
                        status,
                        rows,
                        evidence,
                        performance
                    )

                except Exception as error:

                    import traceback
                    traceback.print_exc()

                    return (
                        f"Search failed: {type(error).__name__}",
                        [],
                        [],
                        {}
                    )

            research_button.click(
                fn=run_research_search,
                inputs=[
                    research_query,
                    research_k,
                    research_rating,
                    research_rerank
                ],
                outputs=[
                    research_status,
                    research_results,
                    research_evidence,
                    research_performance
                ]
            )

            gr.Markdown("---")

            gr.Markdown("## 📋 Query-Level Evaluation")

            research_selector = gr.Dropdown(
                choices=research_details[
                    "Query"
                ].unique().tolist(),
                label="Select Benchmark Query"
            )

            research_query_table = gr.Dataframe(
                interactive=False,
                label="Individual Query Performance"
            )

            def inspect_research_query(query):

                return research_details[
                    research_details["Query"] == query
                ].round(4)

            research_selector.change(
                fn=inspect_research_query,
                inputs=research_selector,
                outputs=research_query_table
            )

            gr.Markdown("---")

            gr.Markdown("## 📥 Download Research Reports")

            with gr.Row():

                gr.File(
                    value=str(
                        research_dir / "benchmark_summary.csv"
                    ),
                    label="Performance Summary"
                )

                gr.File(
                    value=str(
                        research_dir / "benchmark_details.csv"
                    ),
                    label="Detailed Experiments"
                )

                gr.File(
                    value=str(
                        research_dir / "evaluation_report.json"
                    ),
                    label="JSON Research Report"
                )

        with gr.Tab("🍽️ Discover"):

            gr.Markdown("## Explore Restaurants")


            search = gr.Textbox(
                label="Search Restaurants",
                placeholder=(
                    "Search by restaurant name, "
                    "dish, location or cuisine..."
                )
            )


            with gr.Row():

                cuisine = gr.Dropdown(

                    choices=["All"] + sorted(
                        c for c in df["food_style"].unique()
                        if c
                    ),

                    value="All",

                    label="Cuisine"
                )


                location = gr.Dropdown(

                    choices=["All"] + sorted(
                        c for c in df["location"].unique()
                        if c
                    ),

                    value="All",

                    label="Location"
                )


                price = gr.Dropdown(

                    choices=[
                        "All",
                        "$",
                        "$$",
                        "$$$",
                        "$$$$",
                        "$$$$$"
                    ],

                    value="All",

                    label="Price Range"
                )


            rating = gr.Slider(
                minimum=0,
                maximum=5,
                step=0.1,
                value=0,
                label="Minimum Rating"
            )


            find_btn = gr.Button(
                "🔍 Search Restaurants",
                variant="primary"
            )


            count = gr.Markdown(
                "### Featured Restaurants"
            )


            results = gr.HTML(
                restaurant_cards(df.head(12))
            )


            find_btn.click(

                fn=discover,

                inputs=[
                    search,
                    cuisine,
                    location,
                    rating,
                    price
                ],

                outputs=[
                    count,
                    results
                ]
            )


            search.submit(

                fn=discover,

                inputs=[
                    search,
                    cuisine,
                    location,
                    rating,
                    price
                ],

                outputs=[
                    count,
                    results
                ]
            )


        # ====================================================
        # TAB 4 - RECOMMENDATIONS
        # ====================================================

        with gr.Tab("🧠 Recommendations"):

            gr.Markdown(
                "## Content-Based Recommendation Engine"
            )

            gr.Markdown(
                "Find restaurants using TF-IDF "
                "and cosine similarity."
            )


            preference = gr.Textbox(

                label="Describe your preferences",

                placeholder=(
                    "I want Italian pasta with "
                    "a cozy atmosphere..."
                ),

                lines=4
            )


            number = gr.Slider(
                minimum=1,
                maximum=10,
                value=5,
                step=1,
                label="Number of Recommendations"
            )


            recommend_btn = gr.Button(
                "Get Recommendations",
                variant="primary"
            )


            recommended = gr.HTML()


            recommend_btn.click(
                fn=recommend,
                inputs=[preference, number],
                outputs=recommended
            )


            gr.Examples(

                examples=[

                    ["Italian pasta and romantic dining"],

                    ["Fresh seafood with ocean views"],

                    ["Vegetarian food and casual dining"],

                    ["Mexican tacos and spicy food"],

                    ["Japanese sushi and fine dining"]

                ],

                inputs=preference
            )


        # ====================================================
        # TAB 5 - RECIPE EXPLORER
        # ====================================================

        with gr.Tab("🥗 Recipe Explorer"):

            gr.Markdown(
                "## Multimodal Recipe Explorer"
            )


            gr.Markdown(
                f"Explore {len(recipes)} recipe records "
                "and their available image descriptions."
            )


            recipe_query = gr.Textbox(
                label="Search Recipes",
                placeholder="Chicken, pasta, pizza..."
            )


            recipe_btn = gr.Button(
                "Explore Recipes",
                variant="primary"
            )


            recipe_output = gr.JSON(
                value=explore_recipes(""),
                label="Recipe Information"
            )


            recipe_btn.click(
                fn=explore_recipes,
                inputs=recipe_query,
                outputs=recipe_output
            )


        # ====================================================
        # TAB 6 - CUSTOMER REVIEWS
        # ====================================================

        with gr.Tab("💬 Customer Reviews"):

            gr.Markdown(
                "## Customer Review Explorer"
            )


            gr.Markdown(
                f"Explore {len(reviews)} user review records."
            )


            review_query = gr.Textbox(
                label="Search Reviews",
                placeholder="Service, taste, ambience..."
            )


            review_btn = gr.Button(
                "Search Reviews",
                variant="primary"
            )


            review_output = gr.JSON(
                value=explore_reviews(""),
                label="Review Information"
            )


            review_btn.click(
                fn=explore_reviews,
                inputs=review_query,
                outputs=review_output
            )


        # ====================================================
        # TAB 7 - DATA QUALITY
        # ====================================================

        with gr.Tab("🛡️ Data Quality"):

            gr.Markdown("## Dataset Quality Monitoring")


            gr.HTML(f"""

            <div class="kpi-grid">

                <div class="kpi">
                    <div class="kpi-title">
                        Total Records
                    </div>
                    <div class="kpi-value">
                        {len(df)}
                    </div>
                </div>

                <div class="kpi">
                    <div class="kpi-title">
                        Invalid Prices
                    </div>
                    <div class="kpi-value">
                        {invalid_prices}
                    </div>
                </div>

                <div class="kpi">
                    <div class="kpi-title">
                        Invalid Ratings
                    </div>
                    <div class="kpi-value">
                        {invalid_ratings}
                    </div>
                </div>

                <div class="kpi">
                    <div class="kpi-title">
                        Potential Duplicates
                    </div>
                    <div class="kpi-value">
                        {duplicate_count}
                    </div>
                </div>

            </div>

            """)


            gr.Markdown("### Missing Value Analysis")


            missing = (
                df[columns]
                .replace("", pd.NA)
                .isna()
                .sum()
                .reset_index()
            )


            missing.columns = [
                "Field",
                "Missing Values"
            ]


            missing_fig = px.bar(

                missing,

                x="Field",

                y="Missing Values",

                color="Missing Values",

                color_continuous_scale="Purples",

                title="Missing Values by Field"
            )


            gr.Plot(
                value=style_chart(missing_fig),
                show_label=False
            )


            gr.Markdown(
                "### Potential Duplicate Restaurants"
            )


            duplicates = df[
                df.duplicated(
                    subset=["name", "location"],
                    keep=False
                )
            ]


            gr.Dataframe(

                value=duplicates[columns],

                interactive=False,

                label="Records Requiring Review"
            )


            gr.Markdown(
                "Original JSON files remain unchanged. "
                "Invalid numeric ranges are excluded from "
                "dashboard calculations. Potential duplicates "
                "are retained for manual review."
            )


        # ====================================================
        # TAB 8 - DATABASE
        # ====================================================

        with gr.Tab("🗄️ Database"):

            gr.Markdown(
                "## Restaurant Knowledge Base"
            )


            gr.Dataframe(

                value=df[columns],

                interactive=False,

                label="Structured Restaurant Records"
            )


    # ========================================================
    # FOOTER
    # ========================================================

    gr.HTML("""

    <div class="footer">

        <b>DineIQ | AI-Powered Restaurant Intelligence</b>

        <br><br>

        IBM watsonx.ai • FAISS • Sentence Transformers
        • Scikit-learn • Plotly • Gradio

    </div>

    """)


# ============================================================
# APPLICATION LAUNCH
# ============================================================

if __name__ == "__main__":

    app.launch(

        server_name=os.getenv("HOST", "127.0.0.1"),

        server_port=int(os.getenv("PORT", "7860")),

        share=False

    )