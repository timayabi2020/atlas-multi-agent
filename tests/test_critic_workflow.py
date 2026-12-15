
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from copy import deepcopy
from unittest.mock import patch

from main import app
from supervisor_agent import deterministic_fallback

from test_critic_agent import (
    create_research,
    create_strategy,
    SOURCE_URL
)


def run_tests():

    research = create_research()

    analysis = {
        "status": "completed",
        "key_insights": ["Banks are adopting AI."],
        "business_implications": [],
        "opportunities": [],
        "risks": [],
        "evidence_gaps": []
    }

    strategy = create_strategy()

    strategy["supplied_source_urls"] = [
        SOURCE_URL
    ]

    experiments = [
        (
            "Successful strategy verification",
            "strategy",
            "completed",
            "completed",
            "completed",
            "passed"
        ),
        (
            "Failed strategy skips critic",
            "strategy",
            "completed",
            "completed",
            "failed",
            None
        ),
        (
            "Research-only objective",
            "research",
            "completed",
            "completed",
            "completed",
            None
        ),
        (
            "Analysis-only objective",
            "analysis",
            "completed",
            "completed",
            "completed",
            None
        ),
        (
            "Failed research stops workflow",
            "strategy",
            "failed",
            "completed",
            "completed",
            None
        ),
        (
            "Failed analysis stops workflow",
            "strategy",
            "completed",
            "failed",
            "completed",
            None
        ),
        (
            "Critic rejects unknown source",
            "strategy",
            "completed",
            "completed",
            "completed",
            "failed"
        )
    ]

    for i, experiment in enumerate(experiments, 1):

        (
            name,
            objective,
            research_status,
            analysis_status,
            strategy_status,
            expected_critic_status
        ) = experiment

        research_result = deepcopy(research)
        analysis_result = deepcopy(analysis)
        strategy_result = deepcopy(strategy)

        research_result["status"] = research_status
        analysis_result["status"] = analysis_status
        strategy_result["status"] = strategy_status

        if i == 7:
            strategy_result["recommendations"][0][
                "supporting_sources"
            ] = ["https://unknown.example"]

        with (
            patch(
                "main.run_supervisor",
                side_effect=deterministic_fallback
            ),
            patch(
                "main.run_research",
                return_value=research_result
            ) as research_mock,
            patch(
                "main.run_analysis",
                return_value=analysis_result
            ) as analysis_mock,
            patch(
                "main.run_strategy",
                return_value=strategy_result
            ) as strategy_mock
        ):

            result = app.invoke({
                "query": "Analyze AI adoption in banking",
                "objective": objective
            })

            research_mock.assert_called_once()

            should_run_analysis = (
                objective != "research"
                and research_status == "completed"
            )

            should_run_strategy = (
                objective == "strategy"
                and should_run_analysis
                and analysis_status == "completed"
            )

            assert analysis_mock.call_count == int(
                should_run_analysis
            )

            assert strategy_mock.call_count == int(
                should_run_strategy
            )

            if expected_critic_status is None:

                assert "critic" not in result, result

            else:

                assert "critic" in result, result

                assert (
                    result["critic"]["status"]
                    == expected_critic_status
                ), result

        print(f"Experiment {i}: {name} PASSED")

    print(
        f"\nAll {len(experiments)} "
        "workflow experiments passed."
    )


if __name__ == "__main__":
    run_tests()
