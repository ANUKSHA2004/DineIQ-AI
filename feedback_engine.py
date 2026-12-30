# ============================================================
# DINEIQ - USER FEEDBACK ENGINE
# Phase 7 - Human Feedback and Quality Evaluation
# ============================================================

import json
import uuid
import statistics

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from copy import deepcopy


BASE_DIR = Path(__file__).resolve().parent

FEEDBACK_DIR = BASE_DIR / "feedback"

FEEDBACK_DIR.mkdir(
    parents=True,
    exist_ok=True
)


class FeedbackEngine:

    def __init__(self, state=None):

        self.records = deepcopy(
            (state or {}).get("records", {})
        )

        self.max_records = 500

    def submit(
        self,
        response_id,
        helpful,
        rating=None,
        comment="",
        mode="Personal AI"
    ):

        if not isinstance(response_id, str):
            raise ValueError("Invalid response ID")

        response_id = response_id.strip()

        if not response_id:
            raise ValueError("Response ID is required")

        if not isinstance(helpful, bool):
            raise ValueError(
                "Helpful must be True or False"
            )

        if rating is not None:

            if (
                isinstance(rating, bool)
                or not isinstance(rating, (int, float))
                or rating not in [1, 2, 3, 4, 5]
            ):
                raise ValueError(
                    "Rating must be between 1 and 5"
                )

            rating = int(rating)

        comment = str(comment or "").strip()

        if len(comment) > 1000:
            raise ValueError(
                "Comment exceeds 1000 characters"
            )

        existing = self.records.get(
            response_id
        )

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        record = {

            "feedback_id": (
                existing["feedback_id"]
                if existing
                else uuid.uuid4().hex
            ),

            "response_id": response_id,

            "helpful": helpful,

            "rating": rating,

            "comment": comment,

            "mode": str(mode),

            "created_at": (
                existing["created_at"]
                if existing
                else timestamp
            ),

            "updated_at": timestamp
        }

        self.records[response_id] = record

        while len(self.records) > self.max_records:

            oldest = next(iter(self.records))

            del self.records[oldest]

        return {

            "status": (
                "Feedback updated"
                if existing
                else "Feedback submitted"
            ),

            "record": deepcopy(record)
        }

    def get_feedback(self, response_id):

        return deepcopy(
            self.records.get(response_id)
        )

    def summary(self):

        records = list(
            self.records.values()
        )

        total = len(records)

        positive = sum(
            record["helpful"]
            for record in records
        )

        negative = total - positive

        ratings = [

            record["rating"]

            for record in records

            if record["rating"] is not None
        ]

        comments = sum(

            bool(record["comment"])

            for record in records
        )

        return {

            "Total Feedback": total,

            "Helpful Responses": positive,

            "Unhelpful Responses": negative,

            "Satisfaction Rate (%)": (

                round(
                    positive / total * 100,
                    2
                )

                if total else None
            ),

            "Average Rating": (

                round(
                    statistics.mean(ratings),
                    2
                )

                if ratings else None
            ),

            "Rated Responses": len(ratings),

            "Comments Received": comments
        }

    def rating_distribution(self):

        counts = Counter(

            record["rating"]

            for record in self.records.values()

            if record["rating"] is not None
        )

        return {

            f"{rating} Star": counts.get(
                rating,
                0
            )

            for rating in range(1, 6)
        }

    def mode_analytics(self):

        modes = {}

        for record in self.records.values():

            mode = record["mode"]

            if mode not in modes:

                modes[mode] = {

                    "Total": 0,

                    "Helpful": 0,

                    "Unhelpful": 0
                }

            modes[mode]["Total"] += 1

            if record["helpful"]:

                modes[mode]["Helpful"] += 1

            else:

                modes[mode]["Unhelpful"] += 1

        for data in modes.values():

            data["Satisfaction (%)"] = round(

                data["Helpful"]
                / data["Total"]
                * 100,

                2
            )

        return modes

    def recent_feedback(self, limit=10):

        records = sorted(

            self.records.values(),

            key=lambda item: item["updated_at"],

            reverse=True
        )

        return deepcopy(
            records[:max(0, int(limit))]
        )

    def report(self):

        return {

            "Application": "DineIQ",

            "Generated At": datetime.now(
                timezone.utc
            ).isoformat(),

            "Feedback Window": self.max_records,

            "Summary": self.summary(),

            "Rating Distribution": (
                self.rating_distribution()
            ),

            "Mode Analytics": (
                self.mode_analytics()
            )
        }

    def save_report(self):

        filename = (

            "feedback_report_"

            + uuid.uuid4().hex

            + ".json"
        )

        path = FEEDBACK_DIR / filename

        with open(
            path,
            "x",
            encoding="utf-8"
        ) as file:

            json.dump(

                self.report(),

                file,

                indent=4,

                ensure_ascii=False
            )

        return str(path)

    def export(self):

        return {

            "records": deepcopy(
                self.records
            )
        }

    def reset(self):

        self.records.clear()


# ============================================================
# STANDALONE TESTS
# ============================================================

if __name__ == "__main__":

    print("=" * 65)

    print("DINEIQ - FEEDBACK ENGINE TEST")

    print("=" * 65)

    feedback = FeedbackEngine()

    print("\nTEST 1 - INITIALIZATION")

    assert (
        feedback.summary()["Total Feedback"]
        == 0
    )

    print("Initialization successful")

    print("\nTEST 2 - POSITIVE FEEDBACK")

    feedback.submit(

        response_id="response_001",

        helpful=True,

        rating=5,

        comment="Excellent recommendations",

        mode="Personal AI"
    )

    assert (
        feedback.summary()["Helpful Responses"]
        == 1
    )

    print("Positive feedback recorded")

    print("\nTEST 3 - NEGATIVE FEEDBACK")

    feedback.submit(

        response_id="response_002",

        helpful=False,

        rating=2,

        comment="Results need improvement",

        mode="Agentic AI"
    )

    assert (
        feedback.summary()["Unhelpful Responses"]
        == 1
    )

    print("Negative feedback recorded")

    print("\nTEST 4 - DUPLICATE PREVENTION")

    result = feedback.submit(

        response_id="response_001",

        helpful=True,

        rating=4,

        comment="Updated feedback"
    )

    assert result["status"] == "Feedback updated"

    assert (
        feedback.summary()["Total Feedback"]
        == 2
    )

    print("Duplicate prevention verified")

    print("\nTEST 5 - ANALYTICS")

    feedback.submit(

        response_id="response_003",

        helpful=True,

        rating=5,

        mode="Session Memory"
    )

    summary = feedback.summary()

    assert summary["Total Feedback"] == 3

    assert summary["Average Rating"] == 3.67

    assert summary["Satisfaction Rate (%)"] == 66.67

    print(json.dumps(summary, indent=4))

    print("\nTEST 6 - RATING VALIDATION")

    try:

        feedback.submit(

            response_id="invalid",

            helpful=True,

            rating=10
        )

        raise AssertionError(
            "Invalid rating accepted"
        )

    except ValueError:

        print("Invalid rating rejected correctly")

    print("\nTEST 7 - SESSION ISOLATION")

    new_session = FeedbackEngine()

    assert (
        new_session.summary()["Total Feedback"]
        == 0
    )

    restored = FeedbackEngine(
        feedback.export()
    )

    assert restored.summary() == feedback.summary()

    print("Session isolation verified")

    print("\nTEST 8 - REPORT GENERATION")

    report = feedback.report()

    assert "Summary" in report

    assert "Rating Distribution" in report

    assert "Mode Analytics" in report

    assert report["Rating Distribution"]["5 Star"] == 1

    json.dumps(report)

    print("Report generation successful")

    print("\nTEST 9 - FEEDBACK RESET")

    feedback.reset()

    assert (
        feedback.summary()["Total Feedback"]
        == 0
    )

    print("Feedback reset successful")

    print("\n" + "=" * 65)

    print("ALL FEEDBACK TESTS PASSED")

    print("=" * 65)
