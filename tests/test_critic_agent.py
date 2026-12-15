
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from copy import deepcopy
from critic_agent import run_critic


SOURCE_URL = "https://example.com/ai-banking"


def create_research():

    return {
        "status": "completed",
        "evidence": [
            {
                "title": "AI in Banking",
                "url": SOURCE_URL,
                "snippet": "Banks are adopting AI."
            }
        ]
    }


def create_strategy():

    return {
        "status": "completed",
        "executive_summary": (
            "Banks should evaluate AI adoption."
        ),
        "recommendations": [
            {
                "title": "Automate customer support",
                "description": (
                    "Introduce AI-assisted support."
                ),
                "rationale": (
                    "Improve operational efficiency."
                ),
                "priority": "high",
                "time_horizon": "short_term",
                "success_metrics": [
                    "Average resolution time"
                ],
                "risks": [
                    "Incorrect AI responses"
                ],
                "supporting_sources": [
                    SOURCE_URL
                ]
            }
        ],
        "implementation_considerations": [],
        "assumptions": [],
        "limitations": []
    }


def run_tests():

    passed = 0

    def verify(
        name,
        research,
        strategy,
        expected_status,
        expected_code=None,
        supplied_sources=None
    ):

        nonlocal passed

        if supplied_sources is None:
            supplied_sources = [SOURCE_URL]

        result = run_critic(
            research,
            strategy,
            supplied_sources
        )

        assert result["status"] == expected_status, (
            f"{name}: {result}"
        )

        if expected_code:

            codes = {
                issue["code"]
                for issue in result["issues"]
            }

            assert expected_code in codes, result

        passed += 1

        print(f"Experiment {passed}: {name} PASSED")

    # Experiment 1: Valid strategy

    verify(
        "Valid strategy",
        create_research(),
        create_strategy(),
        "passed"
    )

    # Experiment 2: Unknown source

    strategy = create_strategy()

    strategy["recommendations"][0][
        "supporting_sources"
    ] = ["https://unknown.example"]

    verify(
        "Unknown source",
        create_research(),
        strategy,
        "failed",
        "UNKNOWN_SOURCE"
    )

    # Experiment 3: Missing supporting sources

    strategy = create_strategy()

    strategy["recommendations"][0][
        "supporting_sources"
    ] = []

    verify(
        "Missing supporting sources",
        create_research(),
        strategy,
        "failed",
        "UNSUPPORTED_RECOMMENDATION"
    )

    # Experiment 4: Missing success metrics

    strategy = create_strategy()

    strategy["recommendations"][0][
        "success_metrics"
    ] = []

    verify(
        "Missing success metrics",
        create_research(),
        strategy,
        "passed_with_warnings",
        "MISSING_SUCCESS_METRICS"
    )

    # Experiment 5: Missing risks

    strategy = create_strategy()

    strategy["recommendations"][0]["risks"] = []

    verify(
        "Missing risks",
        create_research(),
        strategy,
        "passed_with_warnings",
        "MISSING_RISKS"
    )

    # Experiment 6: Partial research

    research = create_research()

    research["status"] = (
        "completed_with_search_errors"
    )

    verify(
        "Partial research",
        research,
        create_strategy(),
        "passed_with_warnings",
        "PARTIAL_RESEARCH"
    )

    # Experiment 7: Incorrect priority ordering

    strategy = create_strategy()

    first = strategy["recommendations"][0]
    first["priority"] = "low"

    second = deepcopy(first)
    second["title"] = "Improve fraud detection"
    second["priority"] = "high"

    strategy["recommendations"].append(second)

    verify(
        "Incorrect priority ordering",
        create_research(),
        strategy,
        "passed_with_warnings",
        "INCORRECT_PRIORITY_ORDER"
    )

    # Experiment 8: Failed strategy

    strategy = create_strategy()
    strategy["status"] = "failed"

    verify(
        "Failed strategy",
        create_research(),
        strategy,
        "failed",
        "INVALID_STRATEGY_STATUS"
    )

    # Experiment 9: Missing recommendations

    strategy = create_strategy()
    strategy["recommendations"] = []

    verify(
        "Missing recommendations",
        create_research(),
        strategy,
        "failed",
        "MISSING_RECOMMENDATIONS"
    )

    # Experiment 10: Duplicate recommendations

    strategy = create_strategy()

    strategy["recommendations"].append(
        deepcopy(strategy["recommendations"][0])
    )

    verify(
        "Duplicate recommendations",
        create_research(),
        strategy,
        "passed_with_warnings",
        "DUPLICATE_RECOMMENDATION"
    )

    # Experiment 11: Source excluded by token budget

    verify(
        "Excluded evidence source",
        create_research(),
        create_strategy(),
        "failed",
        "UNKNOWN_SOURCE",
        supplied_sources=[]
    )

    # Experiment 12: Original inputs remain intact

    research = create_research()
    strategy = create_strategy()

    original_research = deepcopy(research)
    original_strategy = deepcopy(strategy)

    run_critic(
        research,
        strategy,
        [SOURCE_URL]
    )

    assert research == original_research
    assert strategy == original_strategy

    passed += 1

    print(
        f"Experiment {passed}: "
        "Input immutability PASSED"
    )

    # Experiment 13: Missing context provenance

    result = run_critic(
        create_research(),
        create_strategy()
    )

    assert result["status"] == "passed_with_warnings"

    assert any(
        issue["code"] == "UNVERIFIED_CONTEXT_COVERAGE"
        for issue in result["issues"]
    )

    passed += 1

    print(
        f"Experiment {passed}: "
        "Missing context provenance PASSED"
    )

    print(f"\nAll {passed} experiments passed.")


if __name__ == "__main__":
    run_tests()
