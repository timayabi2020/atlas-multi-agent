import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from copy import deepcopy

from evaluation_engine import (
    evaluate_workflow,
    calculate_score
)

from test_critic_agent import (
    create_research,
    create_strategy,
    SOURCE_URL
)


def create_workflow():

    research = create_research()

    research["evidence"] = [

        {
            "title": f"Evidence {index}",

            "url": (
                SOURCE_URL

                if index == 0

                else (
                    f"https://example.com/"
                    f"evidence-{index}"
                )
            ),

            "snippet": "Supporting research evidence."
        }

        for index in range(5)
    ]

    strategy = create_strategy()

    strategy["supplied_source_urls"] = [

        item["url"]

        for item in research["evidence"]
    ]

    return {

        "research": research,

        "analysis": {
            "status": "completed"
        },

        "strategy": strategy,

        "critic": {
            "status": "passed"
        }
    }


def run_tests():

    # Experiment 1: Perfect structural evaluation

    workflow = create_workflow()

    result = evaluate_workflow(
        workflow,
        "strategy"
    )

    assert result["overall_score"] == 100.0, result

    assert result["evaluated_metrics"] == 7

    print("Experiment 1: Perfect evaluation PASSED")

    # Experiment 2: Research-only evaluation

    result = evaluate_workflow(
        {
            "research": workflow["research"]
        },
        "research"
    )

    assert result["overall_score"] == 100.0

    assert result["citation_validity"] is None

    assert result["critic_acceptance"] is None

    assert result["evaluated_metrics"] == 3

    print("Experiment 2: Research-only PASSED")

    # Experiment 3: Analysis-only evaluation

    result = evaluate_workflow(
        {
            "research": workflow["research"],
            "analysis": workflow["analysis"]
        },
        "analysis"
    )

    assert result["task_completion"] == 100.0

    assert result["overall_score"] == 100.0

    print("Experiment 3: Analysis-only PASSED")

    # Experiment 4: Insufficient evidence coverage

    modified = deepcopy(workflow)

    modified["research"]["evidence"] = (
        modified["research"]["evidence"][:2]
    )

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["evidence_coverage"] == 40.0

    print("Experiment 4: Evidence coverage PASSED")

    # Experiment 5: Duplicate source handling

    modified = deepcopy(workflow)

    modified["research"]["evidence"] = [

        deepcopy(
            workflow["research"]["evidence"][0]
        )

        for _ in range(5)
    ]

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["evidence_coverage"] == 20.0

    print("Experiment 5: Duplicate sources PASSED")

    # Experiment 6: Incomplete evidence

    modified = deepcopy(workflow)

    modified["research"]["evidence"][0][
        "snippet"
    ] = ""

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["evidence_completeness"] == 80.0

    print("Experiment 6: Evidence completeness PASSED")

    # Experiment 7: Invalid citation

    modified = deepcopy(workflow)

    modified["strategy"]["recommendations"][0][
        "supporting_sources"
    ] = [
        SOURCE_URL,
        "https://unknown.example"
    ]

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["citation_validity"] == 50.0

    print("Experiment 7: Invalid citation PASSED")

    # Experiment 8: Citation not supplied to Strategy

    modified = deepcopy(workflow)

    modified["strategy"]["supplied_source_urls"] = [

        "https://example.com/evidence-1"
    ]

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["citation_validity"] == 0.0

    print("Experiment 8: Provenance validation PASSED")

    # Experiment 9: Missing provenance

    modified = deepcopy(workflow)

    del modified["strategy"]["supplied_source_urls"]

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["citation_validity"] is None

    assert result["overall_score"] <= 49.0

    print("Experiment 9: Missing provenance PASSED")

    # Experiment 10: Missing recommendation citations

    modified = deepcopy(workflow)

    modified["strategy"]["recommendations"][0][
        "supporting_sources"
    ] = []

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["citation_validity"] is None

    assert (
        result["recommendation_citation_coverage"]
        == 0.0
    )

    assert result["overall_score"] <= 49.0

    print("Experiment 10: Citation coverage PASSED")

    # Experiment 11: Incomplete recommendation

    modified = deepcopy(workflow)

    modified["strategy"]["recommendations"][0][
        "success_metrics"
    ] = []

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert (
        result["recommendation_completeness"]
        == 0.0
    )

    print("Experiment 11: Recommendation quality PASSED")

    # Experiment 12: Critic rejection

    modified = deepcopy(workflow)

    modified["critic"]["status"] = "failed"

    result = evaluate_workflow(
        modified,
        "strategy"
    )

    assert result["critic_acceptance"] == 0.0

    assert result["task_completion"] == 75.0

    assert result["overall_score"] <= 49.0

    print("Experiment 12: Critic rejection PASSED")

    # Experiment 13: Failed analysis

    result = evaluate_workflow(
        {
            "research": workflow["research"],

            "analysis": {
                "status": "failed"
            }
        },
        "strategy"
    )

    assert result["task_completion"] == 25.0

    assert result["overall_score"] <= 25.0

    print("Experiment 13: Partial workflow PASSED")

    # Experiment 14: Empty workflow

    result = evaluate_workflow(
        {},
        "strategy"
    )

    assert result["overall_score"] == 0.0

    assert result["task_completion"] == 0.0

    print("Experiment 14: Empty workflow PASSED")

    # Experiment 15: Score boundaries

    assert calculate_score(0, 0) is None

    assert calculate_score(10, 5) == 100.0

    assert calculate_score(1, 4) == 25.0

    print("Experiment 15: Score boundaries PASSED")

    # Experiment 16: Invalid objective

    try:

        evaluate_workflow(
            workflow,
            "invalid"
        )

        raise AssertionError(
            "Expected invalid objective error."
        )

    except ValueError:

        pass

    print("Experiment 16: Objective validation PASSED")

    print(
        "\nAll 16 evaluation experiments passed."
    )


if __name__ == "__main__":

    run_tests()
