import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from atlas_service import run_atlas

from telemetry import (
    trace_operation,
    active_collector
)

from telemetry_storage import (
    get_recent_executions,
    get_execution_trace,
    get_operational_metrics,
    get_agent_metrics
)

from evaluation_storage import (
    get_recent_evaluations,
    get_evaluation_metrics
)

from supervisor_agent import deterministic_fallback

from test_evaluation_engine import create_workflow


def run_tests():

    workflow = create_workflow()

    research = workflow["research"]

    strategy = workflow["strategy"]

    analysis = {
        "status": "completed",
        "key_insights": [
            "AI adoption is increasing."
        ],
        "business_implications": [
            "Evaluate automation opportunities."
        ],
        "opportunities": [
            "Customer support automation."
        ],
        "risks": [
            "Incorrect AI responses."
        ],
        "evidence_gaps": []
    }

    # Instrument mocked agents so that telemetry
    # context propagation is tested inside LangGraph.

    @trace_operation("research")
    def mock_research(*args, **kwargs):

        return deepcopy(research)

    @trace_operation("analysis")
    def mock_analysis(*args, **kwargs):

        return deepcopy(analysis)

    @trace_operation("strategy")
    def mock_strategy(*args, **kwargs):

        return deepcopy(strategy)

    @trace_operation("supervisor")
    def mock_supervisor(context):

        return deterministic_fallback(context)

    @trace_operation("research")
    def mock_failed_research(*args, **kwargs):

        failed = deepcopy(research)

        failed["status"] = "failed"

        failed["evidence"] = []

        return failed

    @trace_operation("strategy")
    def mock_invalid_strategy(*args, **kwargs):

        invalid = deepcopy(strategy)

        invalid["recommendations"][0][
            "supporting_sources"
        ] = [
            "https://unknown-source.example"
        ]

        return invalid

    with TemporaryDirectory() as directory:

        with (
            patch(
                "memory_storage.DATA_DIR",
                Path(directory)
            ),

            patch(
                "main.run_research",
                side_effect=mock_research
            ) as research_mock,

            patch(
                "main.run_analysis",
                side_effect=mock_analysis
            ) as analysis_mock,

            patch(
                "main.run_strategy",
                side_effect=mock_strategy
            ) as strategy_mock,

            patch(
                "main.run_supervisor",
                side_effect=mock_supervisor
            )
        ):

            # Experiment 1:
            # Complete instrumented execution.

            result = run_atlas(
                query="Develop an AI adoption strategy.",
                user_id="integration-user",
                objective="strategy",
                memory_enabled=False
            )

            assert result["status"] == (
                "completed"
            ), result

            assert result["evaluation"] is not None

            assert result["evaluation"][
                "overall_score"
            ] == 100.0

            execution_id = result["execution_id"]

            print(
                "Experiment 1: Instrumented execution PASSED"
            )

            # Experiment 2:
            # Execution record persistence.

            executions = get_recent_executions()

            assert len(executions) == 1

            execution = executions[0]

            assert execution["execution_id"] == (
                execution_id
            )

            assert execution["status"] == "completed"

            assert execution["duration_ms"] > 0

            assert execution["critic_status"] == (
                "passed"
            )

            print(
                "Experiment 2: Execution persistence PASSED"
            )

            # Experiment 3:
            # LangGraph telemetry propagation.

            trace = get_execution_trace(
                execution_id
            )

            components = {
                event["component"]
                for event in trace
            }

            expected_components = {
                "atlas_service",
                "supervisor",
                "research",
                "analysis",
                "strategy",
                "critic"
            }

            missing = (
                expected_components - components
            )

            assert not missing, (
                f"Missing telemetry spans: {missing}"
            )

            print(
                "Experiment 3: LangGraph tracing PASSED"
            )

            # Experiment 4:
            # Span correlation and hierarchy.

            root = next(
                event for event in trace
                if event["component"] == "atlas_service"
            )

            assert root["parent_span_id"] is None

            span_ids = {
                event["span_id"]
                for event in trace
            }

            assert len(span_ids) == len(trace)

            for event in trace:

                assert event["execution_id"] == (
                    execution_id
                )

                assert event["duration_ms"] >= 0

                if event["span_id"] != root["span_id"]:

                    assert (
                        event["parent_span_id"]
                        in span_ids
                    ), event

            print(
                "Experiment 4: Span correlation PASSED"
            )

            # Experiment 5:
            # Evaluation persistence.

            evaluations = get_recent_evaluations()

            assert len(evaluations) == 1

            assert evaluations[0][
                "execution_id"
            ] == execution_id

            assert evaluations[0][
                "overall_score"
            ] == 100.0

            assert evaluations[0][
                "evaluation_version"
            ] == "1.0"

            print(
                "Experiment 5: Evaluation persistence PASSED"
            )

            # Experiment 6:
            # Research-only execution.

            analysis_mock.reset_mock()

            strategy_mock.reset_mock()

            research_result = run_atlas(
                query="Research AI governance.",
                user_id="integration-user",
                objective="research",
                memory_enabled=False
            )

            assert research_result["status"] == (
                "completed"
            )

            assert research_result["evaluation"][
                "citation_validity"
            ] is None

            assert research_result["evaluation"][
                "evaluated_metrics"
            ] == 3

            analysis_mock.assert_not_called()

            strategy_mock.assert_not_called()

            research_trace = get_execution_trace(
                research_result["execution_id"]
            )

            research_components = {
                event["component"]
                for event in research_trace
            }

            assert "analysis" not in research_components

            assert "strategy" not in research_components

            assert "critic" not in research_components

            print(
                "Experiment 6: Objective-aware tracing PASSED"
            )

            # Experiment 7:
            # Failed research and partial evaluation.

            research_mock.side_effect = (
                mock_failed_research
            )

            failed_result = run_atlas(
                query="Develop an AI strategy.",
                user_id="integration-user",
                objective="strategy",
                memory_enabled=False
            )

            assert failed_result["status"] == "failed"

            assert failed_result["evaluation"][
                "overall_score"
            ] == 0.0

            failed_trace = get_execution_trace(
                failed_result["execution_id"]
            )

            failed_research_span = next(
                event for event in failed_trace
                if event["component"] == "research"
            )

            assert failed_research_span[
                "status"
            ] == "failed"

            print(
                "Experiment 7: Failed execution evaluation PASSED"
            )

            research_mock.side_effect = mock_research

            # Experiment 8:
            # Critic rejection and citation evaluation.

            strategy_mock.side_effect = (
                mock_invalid_strategy
            )

            rejected_result = run_atlas(
                query="Develop an AI strategy.",
                user_id="integration-user",
                objective="strategy",
                memory_enabled=False
            )

            assert rejected_result["status"] == "failed"

            evaluation = rejected_result["evaluation"]

            assert evaluation["critic_acceptance"] == 0.0

            assert evaluation["citation_validity"] == 0.0

            assert evaluation["overall_score"] <= 49.0

            rejected_trace = get_execution_trace(
                rejected_result["execution_id"]
            )

            critic_span = next(
                event for event in rejected_trace
                if event["component"] == "critic"
            )

            assert critic_span["status"] == "failed"

            print(
                "Experiment 8: Critic rejection evaluation PASSED"
            )

            strategy_mock.side_effect = mock_strategy

            # Experiment 9:
            # Historical operational metrics.

            metrics = get_operational_metrics()

            assert metrics["total_executions"] == 4

            assert metrics["successful_executions"] == 2

            assert metrics["failed_executions"] == 2

            assert metrics["reliability_pct"] == 50.0

            assert metrics["failure_rate_pct"] == 50.0

            assert metrics["p95_latency_ms"] > 0

            print(
                "Experiment 9: Operational aggregation PASSED"
            )

            # Experiment 10:
            # Historical agent metrics.

            agents = get_agent_metrics()

            research_metrics = next(
                agent for agent in agents
                if agent["component"] == "research"
            )

            assert research_metrics["invocations"] == 4

            assert research_metrics["completed"] == 3

            assert research_metrics["failed"] == 1

            assert research_metrics[
                "reliability_pct"
            ] == 75.0

            print(
                "Experiment 10: Agent aggregation PASSED"
            )

            # Experiment 11:
            # Historical evaluation metrics.

            strategy_metrics = get_evaluation_metrics(
                objective="strategy"
            )

            research_metrics = get_evaluation_metrics(
                objective="research"
            )

            assert strategy_metrics[
                "total_evaluations"
            ] == 3

            assert research_metrics[
                "total_evaluations"
            ] == 1

            expected_average = round(
                (
                    100.0
                    + failed_result["evaluation"][
                        "overall_score"
                    ]
                    + rejected_result["evaluation"][
                        "overall_score"
                    ]
                ) / 3,
                2
            )

            assert strategy_metrics["metrics"][
                "overall_score"
            ]["average_score"] == expected_average

            print(
                "Experiment 11: Evaluation aggregation PASSED"
            )

            # Experiment 12:
            # Evaluation failure must not stop Atlas.

            with patch(
                "atlas_service.evaluate_workflow",
                side_effect=RuntimeError(
                    "Simulated evaluation failure"
                )
            ):

                result = run_atlas(
                    query="Develop an AI strategy.",
                    user_id="integration-user",
                    memory_enabled=False
                )

            assert result["status"] == (
                "completed_with_warnings"
            )

            assert result["evaluation"] is None

            assert result["warnings"]

            assert result["workflow"][
                "critic"
            ]["status"] == "passed"

            print(
                "Experiment 12: Evaluation degradation PASSED"
            )

            # Experiment 13:
            # Telemetry persistence failure.

            with patch(
                "atlas_service.save_execution",
                side_effect=RuntimeError(
                    "Simulated database failure"
                )
            ):

                result = run_atlas(
                    query="Develop an AI strategy.",
                    user_id="integration-user",
                    memory_enabled=False
                )

            assert result["status"] == (
                "completed_with_warnings"
            )

            assert result["evaluation"] is not None

            assert result["warnings"]

            assert len(get_recent_executions()) == 5

            print(
                "Experiment 13: Telemetry degradation PASSED"
            )

            # Experiment 14:
            # Evaluation persistence failure.

            with patch(
                "atlas_service.save_evaluation",
                side_effect=RuntimeError(
                    "Simulated evaluation storage failure"
                )
            ):

                result = run_atlas(
                    query="Develop an AI strategy.",
                    user_id="integration-user",
                    memory_enabled=False
                )

            assert result["status"] == (
                "completed_with_warnings"
            )

            assert result["evaluation"] is not None

            assert len(get_recent_executions()) == 6

            assert len(get_recent_evaluations()) == 4

            print(
                "Experiment 14: Evaluation storage degradation PASSED"
            )

            # Experiment 15:
            # Telemetry context cleanup.

            assert active_collector.get() is None

            executions = get_recent_executions()

            execution_ids = {
                item["execution_id"]
                for item in executions
            }

            assert len(execution_ids) == len(executions)

            for item in executions:

                trace = get_execution_trace(
                    item["execution_id"]
                )

                assert all(
                    event["execution_id"]
                    == item["execution_id"]

                    for event in trace
                )

            print(
                "Experiment 15: Execution isolation PASSED"
            )

    print(
        "\nAll 15 observability integration "
        "experiments passed."
    )


if __name__ == "__main__":

    run_tests()
