# ============================================================
# DINEIQ - RETRIEVAL EVALUATION ENGINE
# Phase 4 - Experimental Performance Evaluation
# ============================================================

import json
import time
import math
import re

import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hybrid_engine import (
    get_hybrid_engine,
    safe_text
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "evaluation"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TOP_K = 5


# ============================================================
# AUTOMATIC BENCHMARK QUERIES
# ============================================================

TEST_QUERIES = [

    {
        "query": "Find Japanese restaurants",
        "field": "food_style",
        "keyword": "Japanese"
    },

    {
        "query": "Recommend Italian cuisine",
        "field": "food_style",
        "keyword": "Italian"
    },

    {
        "query": "Suggest Mexican restaurants",
        "field": "food_style",
        "keyword": "Mexican"
    },

    {
        "query": "Find seafood dining options",
        "field": "food_style",
        "keyword": "Seafood"
    },

    {
        "query": "Recommend French restaurants",
        "field": "food_style",
        "keyword": "French"
    },

    {
        "query": "Find American cuisine",
        "field": "food_style",
        "keyword": "American"
    },

    {
        "query": "Suggest Persian cuisine",
        "field": "food_style",
        "keyword": "Persian"
    },

    {
        "query": "Find plant based restaurants",
        "field": "food_style",
        "keyword": "Plant-Based"
    },

    {
        "query": "Recommend restaurants in Pasadena",
        "field": "location",
        "keyword": "Pasadena"
    },

    {
        "query": "Find restaurants in Silver Lake",
        "field": "location",
        "keyword": "Silver Lake"
    },

    {
        "query": "Suggest restaurants in Koreatown",
        "field": "location",
        "keyword": "Koreatown"
    },

    {
        "query": "Find restaurants in Malibu",
        "field": "location",
        "keyword": "Malibu"
    },

    {
        "query": "Recommend restaurants in Glendale",
        "field": "location",
        "keyword": "Glendale"
    },

    {
        "query": "Find restaurants in Long Beach",
        "field": "location",
        "keyword": "Long Beach"
    },

    {
        "query": "Suggest restaurants in Sacramento",
        "field": "location",
        "keyword": "Sacramento"
    }
]


# ============================================================
# EVALUATION METRICS
# ============================================================

def precision_at_k(retrieved, relevant, k=5):

    top_results = retrieved[:k]

    hits = len(
        set(top_results).intersection(relevant)
    )

    return hits / k


def recall_at_k(retrieved, relevant, k=5):

    if not relevant:
        return 0.0

    hits = len(
        set(retrieved[:k]).intersection(relevant)
    )

    return hits / len(relevant)


def ndcg_at_k(retrieved, relevant, k=5):

    dcg = 0.0

    for rank, index in enumerate(
        retrieved[:k],
        start=1
    ):

        if index in relevant:

            dcg += 1.0 / math.log2(rank + 1)

    ideal_count = min(
        len(relevant),
        k
    )

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def reciprocal_rank(retrieved, relevant, k=5):

    for rank, index in enumerate(
        retrieved[:k],
        start=1
    ):

        if index in relevant:
            return 1.0 / rank

    return 0.0


# ============================================================
# EVALUATION ENGINE
# ============================================================

class EvaluationEngine:

    def __init__(self):

        print("Loading Hybrid Retrieval Engine...")

        self.engine = get_hybrid_engine()

        self.restaurants = self.engine.restaurants

        self.documents = self.engine.documents

        self.indices = list(
            range(len(self.restaurants))
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.tfidf_matrix = (
            self.vectorizer.fit_transform(
                self.documents
            )
        )

        print("TF-IDF index ready")

        print(
            "Total restaurants:",
            len(self.restaurants)
        )

    # ========================================================
    # AUTOMATIC RELEVANCE LABELS
    # ========================================================

    def normalize(self, text):

        return " ".join(
            re.findall(
                r"\w+",
                safe_text(text).lower()
            )
        )

    def get_relevant_indices(
        self,
        field,
        keyword
    ):

        relevant = set()

        keyword = self.normalize(keyword)

        for index, record in enumerate(
            self.restaurants
        ):

            value = record.get(field)

            if field == "food_style":

                value = (
                    value
                    or record.get("cuisine")
                )

            text = self.normalize(value)

            if (
                f" {keyword} "
                in f" {text} "
            ):

                relevant.add(index)

        return relevant

    # ========================================================
    # TF-IDF RETRIEVAL
    # ========================================================

    def tfidf_search(self, query, k):

        query_vector = (
            self.vectorizer.transform([query])
        )

        scores = cosine_similarity(
            query_vector,
            self.tfidf_matrix
        )[0]

        ranked = np.argsort(
            -scores,
            kind="stable"
        )

        return [
            int(index)
            for index in ranked
            if scores[index] > 0
        ][:k]

    # ========================================================
    # BM25 RETRIEVAL
    # ========================================================

    def bm25_search(self, query, k):

        results = self.engine.keyword_search(
            query,
            self.indices,
            limit=k
        )

        return [
            index
            for index, score in results
        ]

    # ========================================================
    # SEMANTIC RETRIEVAL
    # ========================================================

    def semantic_search(self, query, k):

        results = self.engine.semantic_search(
            query,
            self.indices,
            limit=k
        )

        return [
            index
            for index, score in results
        ]

    # ========================================================
    # HYBRID RETRIEVAL
    # ========================================================

    def hybrid_search(
        self,
        query,
        k,
        rerank=False
    ):

        limit = max(30, k * 3)

        keyword_results = (
            self.engine.keyword_search(
                query,
                self.indices,
                limit=limit
            )
        )

        semantic_results = (
            self.engine.semantic_search(
                query,
                self.indices,
                limit=limit
            )
        )

        fused = (
            self.engine.reciprocal_rank_fusion(
                keyword_results,
                semantic_results
            )
        )

        if rerank:

            fused = self.engine.rerank(
                query,
                fused[:max(15, k)]
            )

        return [
            index
            for index, score in fused[:k]
        ]

    # ========================================================
    # RETRIEVAL METHODS
    # ========================================================

    def get_methods(self):

        return {

            "TF-IDF": self.tfidf_search,

            "BM25": self.bm25_search,

            "Semantic FAISS": self.semantic_search,

            "Hybrid RRF": (
                lambda query, k:
                self.hybrid_search(
                    query,
                    k,
                    rerank=False
                )
            ),

            "Hybrid + CrossEncoder": (
                lambda query, k:
                self.hybrid_search(
                    query,
                    k,
                    rerank=True
                )
            )
        }

    # ========================================================
    # COMPLETE EVALUATION
    # ========================================================

    def evaluate(self, k=5):

        if k < 1:
            raise ValueError(
                "K must be greater than zero"
            )

        methods = self.get_methods()

        results = []
        benchmark = []

        print("\nPreparing benchmark queries...")

        for test in TEST_QUERIES:

            relevant = self.get_relevant_indices(
                test["field"],
                test["keyword"]
            )

            if not relevant:

                print(
                    "Skipping query without labels:",
                    test["query"]
                )

                continue

            benchmark.append(
                (test["query"], relevant)
            )

        if not benchmark:
            raise ValueError(
                "No queries have relevant records"
            )

        print(
            "Valid benchmark queries:",
            len(benchmark)
        )

        # Model warm-up before measuring latency

        print("\nWarming up retrieval models...")

        for name, method in methods.items():

            print("Preparing:", name)

            method(
                "Japanese restaurant",
                k
            )

        print("\nStarting evaluation...")

        for number, (query, relevant) in enumerate(
            benchmark,
            start=1
        ):

            print(
                f"\n[{number}/{len(benchmark)}] "
                f"{query}"
            )

            for name, method in methods.items():

                start_time = time.perf_counter()

                retrieved = method(
                    query,
                    k
                )

                latency = (
                    time.perf_counter()
                    - start_time
                ) * 1000

                precision = precision_at_k(
                    retrieved,
                    relevant,
                    k
                )

                recall = recall_at_k(
                    retrieved,
                    relevant,
                    k
                )

                ndcg = ndcg_at_k(
                    retrieved,
                    relevant,
                    k
                )

                mrr = reciprocal_rank(
                    retrieved,
                    relevant,
                    k
                )

                result = {

                    "Query": query,

                    "Algorithm": name,

                    "Relevant Records": len(relevant),

                    "Retrieved Records": len(retrieved),

                    f"Precision@{k}": precision,

                    f"Recall@{k}": recall,

                    f"NDCG@{k}": ndcg,

                    f"MRR@{k}": mrr,

                    "Latency (ms)": latency,

                    "Retrieved IDs": [
                        self.restaurants[i].get(
                            "itemId",
                            i
                        )
                        for i in retrieved
                    ]
                }

                results.append(result)

                print(
                    f"  {name:<23}"
                    f"P={precision:.3f} "
                    f"R={recall:.3f} "
                    f"NDCG={ndcg:.3f} "
                    f"Time={latency:.2f}ms"
                )

        detailed_df = pd.DataFrame(results)

        metric_columns = [

            f"Precision@{k}",
            f"Recall@{k}",
            f"NDCG@{k}",
            f"MRR@{k}",
            "Latency (ms)"
        ]

        summary_df = (

            detailed_df
            .groupby("Algorithm")[
                metric_columns
            ]
            .mean()
            .reset_index()
            .sort_values(
                f"NDCG@{k}",
                ascending=False
            )
            .reset_index(drop=True)
        )

        return summary_df, detailed_df

    # ========================================================
    # SAVE EVALUATION REPORTS
    # ========================================================

    def save_results(
        self,
        summary_df,
        detailed_df,
        k=5
    ):

        summary_df.to_csv(
            OUTPUT_DIR / "benchmark_summary.csv",
            index=False
        )

        detailed_df.to_csv(
            OUTPUT_DIR / "benchmark_details.csv",
            index=False
        )

        report = {

            "Project": "DineIQ",

            "Evaluation Date": (
                datetime.now().isoformat()
            ),

            "Total Restaurants": len(
                self.restaurants
            ),

            "Queries Evaluated": int(
                detailed_df["Query"].nunique()
            ),

            "Top K": k,

            "Label Type": (
                "Automatic metadata-based "
                "relevance labels"
            ),

            "Algorithms": (
                summary_df.to_dict(
                    orient="records"
                )
            )
        }

        with open(
            OUTPUT_DIR / "evaluation_report.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\nEvaluation reports saved.")


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("DINEIQ - AI RETRIEVAL BENCHMARK")
    print("=" * 70)

    evaluator = EvaluationEngine()

    summary, details = evaluator.evaluate(
        k=TOP_K
    )

    print("\n" + "=" * 70)
    print("FINAL PERFORMANCE COMPARISON")
    print("=" * 70)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    evaluator.save_results(
        summary,
        details,
        k=TOP_K
    )

    best = summary.iloc[0]

    print("\n" + "=" * 70)

    print(
        "Highest NDCG Algorithm:",
        best["Algorithm"]
    )

    print(
        "Best NDCG@5:",
        round(best["NDCG@5"], 4)
    )

    print(
        "Queries evaluated:",
        details["Query"].nunique()
    )

    print("=" * 70)

    print("EVALUATION COMPLETED SUCCESSFULLY")