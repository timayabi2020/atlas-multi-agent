
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from datetime import datetime, timezone

from telemetry import (
    telemetry_session,
    trace_operation
)

from telemetry_storage import (
    save_execution,
    get_recent_executions,
    get_execution_trace,
    get_operational_metrics,
    get_agent_metrics,
    calculate_percentile
)


@trace_operation("research")
def successful_research():

    return {"status": "completed"}


@trace_operation("research")
def failed_research():

    return {"status": "failed"}


def create_execution(
    execution_id,
    status="completed",
    duration=1000,
    memory_count=0,
    request_mode="intelligence"
):

    return {
        "execution_id": execution_id,

        "started_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "duration_ms": duration,

        "objective": "strategy",

        "request_mode": request_mode,

        "status": status,

        "memory_count": memory_count,

        "critic_status": None,

        "warning_count": int(
            status == "completed_with_warnings"
        )
    }


def run_tests():

    with TemporaryDirectory() as directory:

        with patch(
            "memory_storage.DATA_DIR",
            Path(directory)
        ):

            # Experiment 1: Empty database

            metrics = get_operational_metrics()

            assert metrics["total_executions"] == 0
            assert metrics["reliability_pct"] is None

            print("Experiment 1: Empty database PASSED")

            # Experiment 2: Persist successful execution

            with telemetry_session("execution-001") as collector:

                successful_research()

                events = collector.get_events()

            save_execution(
                create_execution(
                    "execution-001",
                    duration=1000,
                    memory_count=1
                ),
                events
            )

            assert len(get_recent_executions()) == 1

            print("Experiment 2: Execution persistence PASSED")

            # Experiment 3: Persistent trace retrieval

            trace = get_execution_trace(
                "execution-001"
            )

            assert len(trace) == 1
            assert trace[0]["component"] == "research"

            assert trace[0]["status"] == "completed"

            print("Experiment 3: Trace retrieval PASSED")

            # Experiment 4: Failed execution

            with telemetry_session("execution-002") as collector:

                failed_research()

                events = collector.get_events()

            save_execution(
                create_execution(
                    "execution-002",
                    status="failed",
                    duration=3000
                ),
                events
            )

            print("Experiment 4: Failure persistence PASSED")

            # Experiment 5: Warning execution

            save_execution(
                create_execution(
                    "execution-003",
                    status="completed_with_warnings",
                    duration=2000
                ),
                []
            )

            metrics = get_operational_metrics()

            assert metrics["total_executions"] == 3
            assert metrics["successful_executions"] == 2
            assert metrics["failed_executions"] == 1
            assert metrics["warning_executions"] == 1

            print("Experiment 5: Warning execution PASSED")

            # Experiment 6: Reliability calculations

            assert metrics["reliability_pct"] == 66.67

            assert metrics["failure_rate_pct"] == 33.33

            print("Experiment 6: Reliability metrics PASSED")

            # Experiment 7: Latency calculations

            assert metrics["average_latency_ms"] == 2000

            assert metrics["p50_latency_ms"] == 2000

            assert metrics["p95_latency_ms"] == 3000

            assert calculate_percentile([], 95) is None

            print("Experiment 7: Latency metrics PASSED")

            # Experiment 8: Memory utilization

            assert metrics["memory_utilization_pct"] == 33.33

            print("Experiment 8: Memory utilization PASSED")

            # Experiment 9: Agent-level metrics

            agents = get_agent_metrics()

            research = next(
                item for item in agents
                if item["component"] == "research"
            )

            assert research["invocations"] == 2
            assert research["completed"] == 1
            assert research["failed"] == 1
            assert research["reliability_pct"] == 50.0

            print("Experiment 9: Agent metrics PASSED")

            # Experiment 10: Memory-only exclusion

            save_execution(
                create_execution(
                    "execution-004",
                    status="memory_processed",
                    request_mode="memory"
                ),
                []
            )

            assert len(get_recent_executions()) == 4

            assert get_operational_metrics()[
                "total_executions"
            ] == 3

            print("Experiment 10: Memory-only exclusion PASSED")

            # Experiment 11: Execution identity mismatch

            with telemetry_session("wrong-id") as collector:

                successful_research()

                events = collector.get_events()

            try:

                save_execution(
                    create_execution("execution-005"),
                    events
                )

                raise AssertionError(
                    "Expected identity validation failure."
                )

            except ValueError:

                pass

            assert len(get_recent_executions()) == 4

            print("Experiment 11: Identity validation PASSED")

            # Experiment 12: Recent execution limit

            assert len(
                get_recent_executions(limit=2)
            ) == 2

            print("Experiment 12: Execution limit PASSED")

    print(
        "\nAll 12 telemetry storage experiments passed."
    )


if __name__ == "__main__":

    run_tests()
