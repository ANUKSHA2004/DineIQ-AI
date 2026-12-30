# ============================================================
# DINEIQ - AI PERFORMANCE MONITORING ENGINE
# Phase 7 - Observability and Performance Analytics
# ============================================================

import json
import math
import statistics
import uuid

from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from copy import deepcopy


BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


class MonitoringEngine:

    def __init__(self, state=None):

        self.events = deepcopy(
            (state or {}).get("events", [])
        )

        self.max_events = 500

    def record(
        self,
        mode,
        latency,
        success=True,
        tools=None,
        restaurants=0,
        recipes=0,
        error_type=None
    ):

        latency = float(latency)

        if latency < 0 or not math.isfinite(latency):
            raise ValueError("Invalid latency")

        if not isinstance(success, bool):
            raise ValueError("Success must be boolean")

        restaurants = int(restaurants)
        recipes = int(recipes)

        if restaurants < 0 or recipes < 0:
            raise ValueError("Invalid retrieval count")

        if isinstance(tools, str):
            tools = [tools]

        tool_names = []

        for tool in tools or []:

            if isinstance(tool, dict):
                name = (
                    tool.get("tool")
                    or tool.get("Tool")
                    or tool.get("name")
                    or "Unknown"
                )
            else:
                name = str(tool)

            tool_names.append(str(name))

        event = {

            "event_id": uuid.uuid4().hex,

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "mode": str(mode),

            "latency_seconds": round(latency, 4),

            "success": success,

            "tools": tool_names,

            "tool_count": len(tool_names),

            "restaurants": restaurants,

            "recipes": recipes,

            "error_type": error_type
        }

        self.events.append(event)

        self.events = self.events[-self.max_events:]

        return deepcopy(event)

    def summary(self):

        total = len(self.events)

        successful = sum(
            event["success"]
            for event in self.events
        )

        failed = total - successful

        latencies = sorted(
            event["latency_seconds"]
            for event in self.events
        )

        average = (
            statistics.mean(latencies)
            if latencies else 0
        )

        median = (
            statistics.median(latencies)
            if latencies else 0
        )

        p95 = (
            latencies[math.ceil(total * 0.95) - 1]
            if total else 0
        )

        return {

            "Total Requests": total,

            "Successful Requests": successful,

            "Failed Requests": failed,

            "Success Rate (%)": (
                round(successful / total * 100, 2)
                if total else None
            ),

            "Failure Rate (%)": (
                round(failed / total * 100, 2)
                if total else None
            ),

            "Average Latency (s)": round(average, 4),

            "Median Latency (s)": round(median, 4),

            "P95 Latency (s)": round(p95, 4),

            "Minimum Latency (s)": (
                min(latencies) if latencies else 0
            ),

            "Maximum Latency (s)": (
                max(latencies) if latencies else 0
            ),

            "Tools Executed": sum(
                event["tool_count"]
                for event in self.events
            ),

            "Restaurants Retrieved": sum(
                event["restaurants"]
                for event in self.events
            ),

            "Recipes Retrieved": sum(
                event["recipes"]
                for event in self.events
            )
        }

    def tool_usage(self):

        counter = Counter()

        for event in self.events:
            counter.update(event["tools"])

        return dict(counter.most_common())

    def mode_distribution(self):

        return dict(
            Counter(
                event["mode"]
                for event in self.events
            )
        )

    def latency_history(self):

        return [

            {
                "Request": index,
                "Mode": event["mode"],
                "Latency": event["latency_seconds"],
                "Success": event["success"]
            }

            for index, event in enumerate(
                self.events,
                start=1
            )
        ]

    def recent_events(self, limit=10):

        limit = max(0, int(limit))

        if not limit:
            return []

        return deepcopy(
            self.events[-limit:][::-1]
        )

    def report(self):

        return {

            "Application": "DineIQ",

            "Generated At": datetime.now(
                timezone.utc
            ).isoformat(),

            "Monitoring Window": self.max_events,

            "Performance": self.summary(),

            "Tool Usage": self.tool_usage(),

            "Execution Modes": self.mode_distribution(),

            "Latency History": self.latency_history()
        }

    def save_report(self):

        filename = (
            "performance_"
            + uuid.uuid4().hex
            + ".json"
        )

        path = REPORT_DIR / filename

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
            "events": deepcopy(self.events)
        }

    def reset(self):

        self.events.clear()


# ============================================================
# STANDALONE TESTS - SYNTHETIC DATA
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("DINEIQ - MONITORING ENGINE TEST")
    print("=" * 60)

    monitor = MonitoringEngine()

    print("\nTEST 1 - INITIALIZATION")

    assert monitor.summary()["Total Requests"] == 0

    print("Initialization successful")

    print("\nTEST 2 - REQUEST TRACKING")

    monitor.record(
        mode="Personalized Agent",
        latency=2.45,
        success=True,
        tools=[
            "restaurant_search",
            "restaurant_comparison"
        ],
        restaurants=5
    )

    monitor.record(
        mode="Session Memory",
        latency=0.04,
        success=True
    )

    monitor.record(
        mode="Recipe Search",
        latency=1.20,
        success=True,
        tools=["recipe_search"],
        recipes=3
    )

    assert monitor.summary()["Total Requests"] == 3

    print("Request tracking successful")

    print("\nTEST 3 - FAILURE TRACKING")

    monitor.record(
        mode="AI Agent",
        latency=1.50,
        success=False,
        error_type="SimulatedTimeout"
    )

    assert monitor.summary()["Failed Requests"] == 1

    print("Failure tracking successful")

    print("\nTEST 4 - PERFORMANCE METRICS")

    metrics = monitor.summary()

    assert metrics["Success Rate (%)"] == 75.0
    assert metrics["P95 Latency (s)"] == 2.45
    assert metrics["Tools Executed"] == 3
    assert metrics["Restaurants Retrieved"] == 5
    assert metrics["Recipes Retrieved"] == 3

    print(json.dumps(metrics, indent=4))

    print("\nTEST 5 - TOOL ANALYTICS")

    assert monitor.tool_usage()["restaurant_search"] == 1

    print(json.dumps(monitor.tool_usage(), indent=4))

    print("\nTEST 6 - SESSION ISOLATION")

    second_session = MonitoringEngine()

    assert second_session.summary()["Total Requests"] == 0

    restored = MonitoringEngine(monitor.export())

    assert restored.summary() == monitor.summary()

    print("Session isolation verified")

    print("\nTEST 7 - REPORT GENERATION")

    report = monitor.report()

    assert "Performance" in report
    assert "Latency History" in report

    json.dumps(report)

    print("Report generation successful")

    print("\nTEST 8 - MONITORING RESET")

    monitor.reset()

    assert monitor.summary()["Total Requests"] == 0

    print("Monitoring reset successful")

    print("\n" + "=" * 60)
    print("ALL MONITORING TESTS PASSED")
    print("=" * 60)
