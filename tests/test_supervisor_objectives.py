"""Run supervisor objective experiments directly from any working directory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from supervisor_agent import (
    deterministic_fallback,
    validate_decision
)


def run_tests():

    experiments = [
        # Objective, Research, Analysis, Strategy,
        # Proposed action, Expected action

        (
            "research", None, None, None,
            "research", "research"
        ),
        (
            "research", "completed", None, None,
            "analysis", "finish"
        ),
        (
            "analysis", "completed", None, None,
            "finish", "analysis"
        ),
        (
            "analysis", "completed", "completed", None,
            "strategy", "finish"
        ),
        (
            "strategy", "completed", None, None,
            "finish", "analysis"
        ),
        (
            "strategy", "completed", "completed", None,
            "finish", "strategy"
        ),
        (
            "strategy", "completed", "completed",
            "completed", "finish", "finish"
        ),
        (
            "strategy", "failed", None, None,
            "analysis", "finish"
        ),
        (
            "strategy", "completed", "failed", None,
            "strategy", "finish"
        ),
        (
            "strategy", "completed_with_search_errors",
            None, None, "analysis", "analysis"
        ),
        (
            "strategy", "insufficient_evidence",
            None, None, "analysis", "finish"
        ),
        (
            "strategy", None, None, None,
            "strategy", "research"
        )
    ]

    for i, experiment in enumerate(experiments, 1):

        (
            objective,
            research,
            analysis,
            strategy,
            proposed,
            expected
        ) = experiment

        context = {
            "query": "Analyze AI adoption in banking",
            "objective": objective,
            "research_status": research,
            "analysis_status": analysis,
            "strategy_status": strategy
        }

        fallback = deterministic_fallback(context)

        result = validate_decision(
            context,
            {
                "next_agent": proposed,
                "reason": "Test proposal"
            }
        )

        assert fallback["next_agent"] == expected
        assert result["next_agent"] == expected

        expected_source = (
            "llm" if proposed == expected
            else "guardrail"
        )

        assert result["decision_source"] == expected_source

        print(f"Experiment {i}: PASSED")

    print(
        f"\nAll {len(experiments)} experiments passed."
    )


if __name__ == "__main__":
    run_tests()
