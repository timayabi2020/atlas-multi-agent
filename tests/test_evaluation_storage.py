
from pathlib import Path
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tempfile import TemporaryDirectory

from unittest.mock import patch

from evaluation_engine import evaluate_workflow

from evaluation_storage import (
    save_evaluation,
    get_recent_evaluations,
    get_evaluation_metrics
)

from telemetry_storage import save_execution

from test_telemtry_storage import (
    create_execution
)

from test_evaluation_engine import (
    create_workflow
)


def run_tests():

    with TemporaryDirectory() as directory:

        with patch(
            "memory_storage.DATA_DIR",
            Path(directory)
        ):

            # Experiment 1: Empty evaluations

            metrics = get_evaluation_metrics()

            assert metrics["total_evaluations"] == 0

            assert metrics["metrics"][
                "overall_score"
            ]["average_score"] is None

            print("Experiment 1: Empty evaluations PASSED")

            # Experiment 2: Evaluation persistence

            workflow = create_workflow()

            evaluation = evaluate_workflow(
                workflow,
                "strategy"
            )

            save_execution(
                create_execution("execution-001"),
                []
            )

            save_evaluation(
                "execution-001",
                evaluation
            )

            records = get_recent_evaluations()

            assert len(records) == 1

            assert records[0][
                "overall_score"
            ] == 100.0

            print("Experiment 2: Persistence PASSED")

            # Experiment 3: Idempotent evaluation writes

            save_evaluation(
                "execution-001",
                evaluation
            )

            assert len(
                get_recent_evaluations()
            ) == 1

            print("Experiment 3: Idempotency PASSED")

            # Experiment 4: Historical aggregation

            workflow["critic"]["status"] = "failed"

            failed_evaluation = evaluate_workflow(
                workflow,
                "strategy"
            )

            save_execution(
                create_execution(
                    "execution-002",
                    status="failed"
                ),
                []
            )

            save_evaluation(
                "execution-002",
                failed_evaluation
            )

            metrics = get_evaluation_metrics()

            assert metrics["total_evaluations"] == 2

            assert metrics["metrics"][
                "critic_acceptance"
            ]["average_score"] == 50.0

            expected_average = round(
                (
                    100.0
                    + failed_evaluation["overall_score"]
                ) / 2,
                2
            )

            assert metrics["metrics"][
                "overall_score"
            ]["average_score"] == expected_average

            print("Experiment 4: Aggregation PASSED")

            # Experiment 5: Objective isolation

            research_evaluation = evaluate_workflow(
                create_workflow(),
                "research"
            )

            execution = create_execution(
                "execution-003"
            )

            execution["objective"] = "research"

            save_execution(execution, [])

            save_evaluation(
                "execution-003",
                research_evaluation
            )

            assert get_evaluation_metrics(
                "strategy"
            )["total_evaluations"] == 2

            assert get_evaluation_metrics(
                "research"
            )["total_evaluations"] == 1

            print("Experiment 5: Objective isolation PASSED")

            # Experiment 6: Evaluation version isolation

            version_two = evaluation.copy()

            version_two["evaluation_version"] = "2.0"

            save_evaluation(
                "execution-001",
                version_two
            )

            assert get_evaluation_metrics(
                "strategy",
                "1.0"
            )["total_evaluations"] == 2

            assert get_evaluation_metrics(
                "strategy",
                "2.0"
            )["total_evaluations"] == 1

            print("Experiment 6: Version isolation PASSED")

            # Experiment 7: Non-applicable metrics

            metrics = get_evaluation_metrics(
                "research"
            )

            assert metrics["metrics"][
                "citation_validity"
            ]["average_score"] is None

            assert metrics["metrics"][
                "citation_validity"
            ]["sample_count"] == 0

            print("Experiment 7: Metric applicability PASSED")

            # Experiment 8: Recent evaluation limit

            assert len(
                get_recent_evaluations(limit=2)
            ) == 2

            print("Experiment 8: Evaluation limit PASSED")

    print(
        "\nAll 8 evaluation storage experiments passed."
    )


if __name__ == "__main__":

    run_tests()
