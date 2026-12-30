# ============================================================
# DINEIQ - HYBRID RETRIEVAL ENGINE
# Phase 4 - Advanced Information Retrieval
# ============================================================

import json
import re
import time
import logging

import numpy as np
import faiss

from pathlib import Path
from functools import lru_cache

from rank_bm25 import BM25Okapi

from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder
)

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "structured_restaurant_data.json"
)

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL = (
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

RRF_CONSTANT = 60

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger("DineIQ-Hybrid")


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def safe_text(value):

    if value is None:
        return ""

    if isinstance(value, list):
        return ", ".join(
            safe_text(item) for item in value
        )

    if isinstance(value, dict):
        return " ".join(
            safe_text(item)
            for item in value.values()
        )

    return str(value).strip()


def safe_number(value, default=0.0):

    try:
        number = float(value)

        if np.isfinite(number):
            return number

    except (TypeError, ValueError):
        pass

    return default


def tokenize(text):

    stopwords = {
        "the", "a", "an", "is", "are",
        "for", "in", "of", "to", "with",
        "and", "or", "me", "please",
        "find", "suggest", "recommend",
        "restaurant", "restaurants"
    }

    tokens = re.findall(
        r"\b\w+\b",
        str(text).lower()
    )

    return [
        token for token in tokens
        if token not in stopwords
        and len(token) > 1
    ]


# ============================================================
# HYBRID RETRIEVAL ENGINE
# ============================================================

class HybridRestaurantEngine:

    def __init__(self):

        logger.info(
            "Initializing DineIQ Hybrid Engine"
        )

        self.restaurants = self.load_data()

        self.documents = [
            self.build_document(record)
            for record in self.restaurants
        ]

        self.tokenized_documents = [
            tokenize(document)
            for document in self.documents
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_documents
        )

        logger.info("BM25 index created")

        self.encoder = SentenceTransformer(
            EMBEDDING_MODEL,
            device="cpu"
        )

        logger.info("Embedding model loaded")

        embeddings = self.encoder.encode(
            self.documents,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        self.embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

        dimension = self.embeddings.shape[1]

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(self.embeddings)

        self.reranker = None

        logger.info(
            "FAISS index created with %d records",
            self.index.ntotal
        )

    # ========================================================
    # DATA LOADING
    # ========================================================

    def load_data(self):

        if not DATA_PATH.exists():

            raise FileNotFoundError(
                f"Dataset missing: {DATA_PATH}"
            )

        with open(
            DATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        if not isinstance(data, list):
            raise ValueError(
                "Expected restaurant records as a list"
            )

        data = [
            record for record in data
            if isinstance(record, dict)
        ]

        if not data:
            raise ValueError("Restaurant dataset is empty")

        logger.info(
            "Loaded %d restaurants",
            len(data)
        )

        return data

    # ========================================================
    # DOCUMENT GENERATION
    # ========================================================

    def build_document(self, record):

        fields = [
            record.get("name"),
            record.get("location"),
            record.get("food_style"),
            record.get("cuisine"),
            record.get("type"),
            record.get("signatures"),
            record.get("signature_dishes"),
            record.get("vibe"),
            record.get("environment"),
            record.get("highlights")
        ]

        return " ".join(
            safe_text(field)
            for field in fields
            if field
        )

    # ========================================================
    # FILTERING
    # ========================================================

    def eligible_indices(
        self,
        min_rating=0,
        location=None,
        cuisine=None
    ):

        eligible = []

        for index, record in enumerate(
            self.restaurants
        ):

            rating = safe_number(
                record.get("rating")
            )

            if rating < float(min_rating):
                continue

            record_location = safe_text(
                record.get("location")
            ).lower()

            record_cuisine = safe_text(
                record.get("food_style")
                or record.get("cuisine")
            ).lower()

            if location and location != "All":

                if location.lower() not in record_location:
                    continue

            if cuisine and cuisine != "All":

                if cuisine.lower() not in record_cuisine:
                    continue

            eligible.append(index)

        return eligible

    # ========================================================
    # BM25 KEYWORD SEARCH
    # ========================================================

    def keyword_search(
        self,
        query,
        eligible,
        limit=30
    ):

        tokens = tokenize(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)

        ranked = sorted(
            eligible,
            key=lambda i: scores[i],
            reverse=True
        )

        return [
            (i, float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ][:limit]

    # ========================================================
    # FAISS SEMANTIC SEARCH
    # ========================================================

    def semantic_search(
        self,
        query,
        eligible,
        limit=30
    ):

        vector = self.encoder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32
        )

        scores, indices = self.index.search(
            vector,
            self.index.ntotal
        )

        eligible_set = set(eligible)

        results = []

        for index, score in zip(
            indices[0],
            scores[0]
        ):

            index = int(index)

            if index in eligible_set:

                results.append(
                    (index, float(score))
                )

            if len(results) >= limit:
                break

        return results

    # ========================================================
    # RECIPROCAL RANK FUSION
    # ========================================================

    def reciprocal_rank_fusion(
        self,
        keyword_results,
        semantic_results
    ):

        combined = {}

        for results in [
            keyword_results,
            semantic_results
        ]:

            for rank, (index, _) in enumerate(
                results,
                start=1
            ):

                combined[index] = (
                    combined.get(index, 0.0)
                    + 1.0 / (RRF_CONSTANT + rank)
                )

        return sorted(
            combined.items(),
            key=lambda item: item[1],
            reverse=True
        )

    # ========================================================
    # CROSS-ENCODER RERANKING
    # ========================================================

    def rerank(self, query, candidates):

        if not candidates:
            return []

        if self.reranker is None:

            logger.info(
                "Loading Cross-Encoder model"
            )

            self.reranker = CrossEncoder(
                RERANKER_MODEL,
                device="cpu"
            )

        pairs = [
            (query, self.documents[index])
            for index, _ in candidates
        ]

        scores = self.reranker.predict(
            pairs,
            show_progress_bar=False
        )

        results = [
            (
                index,
                float(score)
            )
            for (index, _), score
            in zip(candidates, scores)
        ]

        return sorted(
            results,
            key=lambda item: item[1],
            reverse=True
        )

    # ========================================================
    # EXPLAINABLE RETRIEVAL
    # ========================================================

    def explain_match(
        self,
        query,
        index
    ):

        query_tokens = set(
            tokenize(query)
        )

        document_tokens = set(
            self.tokenized_documents[index]
        )

        matched = sorted(
            query_tokens.intersection(
                document_tokens
            )
        )

        record = self.restaurants[index]

        return {
            "Matched Keywords": matched,
            "Cuisine": safe_text(
                record.get("food_style")
                or record.get("cuisine")
            ),
            "Atmosphere": safe_text(
                record.get("vibe")
                or record.get("environment")
            ),
            "Signature Dishes": safe_text(
                record.get("signatures")
                or record.get("signature_dishes")
            )
        }

    # ========================================================
    # MAIN SEARCH FUNCTION
    # ========================================================

    def search(
        self,
        query,
        top_k=5,
        min_rating=0,
        location=None,
        cuisine=None,
        use_reranker=True
    ):

        start_time = time.perf_counter()

        query = str(query or "").strip()

        if not query:
            raise ValueError(
                "Search query cannot be empty"
            )

        top_k = max(1, int(top_k))

        candidate_limit = max(
            30,
            top_k * 3
        )

        eligible = self.eligible_indices(
            min_rating=min_rating,
            location=location,
            cuisine=cuisine
        )

        keyword_results = self.keyword_search(
            query,
            eligible,
            candidate_limit
        )

        semantic_results = self.semantic_search(
            query,
            eligible,
            candidate_limit
        )

        fused_results = self.reciprocal_rank_fusion(
            keyword_results,
            semantic_results
        )

        keyword_scores = dict(keyword_results)
        semantic_scores = dict(semantic_results)
        fusion_scores = dict(fused_results)

        reranker_scores = {}

        reranker_status = "Disabled"

        final_results = fused_results

        if use_reranker and fused_results:

            try:

                reranked = self.rerank(
                    query,
                    fused_results[:max(15, top_k)]
                )

                reranker_scores = dict(reranked)

                final_results = reranked

                reranker_status = "Active"

            except Exception as error:

                logger.warning(
                    "Reranker unavailable: %s",
                    error
                )

                reranker_status = (
                    "Unavailable - using RRF"
                )

        output = []

        for rank, (index, _) in enumerate(
            final_results[:top_k],
            start=1
        ):

            record = self.restaurants[index]

            result = {
                "Rank": rank,

                "Restaurant ID": record.get(
                    "itemId",
                    index
                ),

                "Restaurant": record.get(
                    "name",
                    "N/A"
                ),

                "Location": record.get(
                    "location",
                    "N/A"
                ),

                "Cuisine": record.get(
                    "food_style"
                ) or record.get("cuisine", "N/A"),

                "Rating": safe_number(
                    record.get("rating")
                ),

                "Price Range": record.get(
                    "price_range"
                ),

                "BM25 Score": round(
                    keyword_scores.get(index, 0),
                    4
                ),

                "Semantic Similarity": (
                    round(semantic_scores[index], 4)
                    if index in semantic_scores
                    else None
                ),

                "RRF Score": round(
                    fusion_scores[index],
                    6
                ),

                "Cross Encoder Score": (
                    round(reranker_scores[index], 4)
                    if index in reranker_scores
                    else None
                ),

                "Explanation": self.explain_match(
                    query,
                    index
                )
            }

            output.append(result)

        elapsed = round(
            time.perf_counter() - start_time,
            3
        )

        performance = {
            "Total Restaurants": len(
                self.restaurants
            ),

            "Eligible Restaurants": len(eligible),

            "BM25 Candidates": len(
                keyword_results
            ),

            "Semantic Candidates": len(
                semantic_results
            ),

            "Fusion Candidates": len(
                fused_results
            ),

            "Returned Results": len(output),

            "Cross Encoder": reranker_status,

            "Latency Seconds": elapsed
        }

        return output, performance


# ============================================================
# CACHED ENGINE
# ============================================================

@lru_cache(maxsize=1)
def get_hybrid_engine():

    return HybridRestaurantEngine()


# ============================================================
# APPLICATION INTERFACE
# ============================================================

def hybrid_search(
    query,
    top_k=5,
    min_rating=0,
    use_reranker=True
):

    engine = get_hybrid_engine()

    return engine.search(
        query=query,
        top_k=top_k,
        min_rating=min_rating,
        use_reranker=use_reranker
    )


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("DINEIQ - HYBRID RETRIEVAL ENGINE")
    print("=" * 65)

    engine = get_hybrid_engine()

    query = (
        "Japanese restaurant with a romantic "
        "atmosphere and traditional Japanese cuisine"
    )

    results, performance = engine.search(
        query=query,
        top_k=3,
        min_rating=4.0,
        use_reranker=True
    )

    print("\nSEARCH QUERY")
    print(query)

    print("\nHYBRID SEARCH RESULTS")
    print("=" * 65)

    for result in results:

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False,
                default=str
            )
        )

    print("\nPERFORMANCE METRICS")
    print("=" * 65)

    print(
        json.dumps(
            performance,
            indent=4,
            ensure_ascii=False
        )
    )

    assert len(results) <= 3

    assert all(
        result["Rating"] >= 4.0
        for result in results
    )

    print("\nHYBRID SEARCH TEST COMPLETED")