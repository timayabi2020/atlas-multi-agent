"""Persist execution traces and calculate historical operational metrics.

SQLite transactions store an execution with its events in telemetry.db. Query
helpers report observed reliability and latency, not provider token usage/cost.
"""

import sqlite3
import math

from contextlib import contextmanager
from statistics import mean, median
from typing import TypedDict

import memory_storage

from telemetry import TelemetryEvent


class ExecutionRecord(TypedDict):

    execution_id: str
    started_at: str
    duration_ms: float
    objective: str
    request_mode: str
    status: str
    memory_count: int
    critic_status: str | None
    warning_count: int


@contextmanager
def open_telemetry_database():
    """Yield a schema-initialized SQLite connection with foreign keys and WAL.

    Commit on success, roll back on failure, and always close the connection.
    """
    memory_storage.DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    database_path = (
        memory_storage.DATA_DIR / "telemetry.db"
    )

    connection = sqlite3.connect(
        database_path,
        timeout=10
    )

    connection.row_factory = sqlite3.Row

    try:

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA journal_mode = WAL"
        )

        initialize_database(connection)

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


def initialize_database(connection):
    """Create execution/event tables and query indexes if they do not exist."""
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS executions (
            execution_id TEXT PRIMARY KEY,
            started_at TEXT NOT NULL,
            duration_ms REAL NOT NULL,
            objective TEXT NOT NULL,
            request_mode TEXT NOT NULL,
            status TEXT NOT NULL,
            memory_count INTEGER NOT NULL,
            critic_status TEXT,
            warning_count INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS telemetry_events (
            span_id TEXT PRIMARY KEY,
            execution_id TEXT NOT NULL,
            parent_span_id TEXT,
            component TEXT NOT NULL,
            started_at TEXT NOT NULL,
            duration_ms REAL NOT NULL,
            status TEXT NOT NULL,
            error_type TEXT,

            FOREIGN KEY (execution_id)
                REFERENCES executions(execution_id)
                ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_events_execution
            ON telemetry_events(execution_id);

        CREATE INDEX IF NOT EXISTS idx_events_component
            ON telemetry_events(component);

        CREATE INDEX IF NOT EXISTS idx_executions_started
            ON executions(started_at);
    """)


def save_execution(
    execution: ExecutionRecord,
    events: list[TelemetryEvent]
):
    """Insert one execution and its events in the same transaction.

    Reject mismatched execution IDs before writing. Duplicate identifiers and
    database failures propagate rather than silently replacing historical data.
    """
    if any(
        event["execution_id"]
        != execution["execution_id"]
        for event in events
    ):

        raise ValueError(
            "Telemetry execution identity mismatch."
        )

    with open_telemetry_database() as connection:

        connection.execute("""
            INSERT INTO executions (
                execution_id,
                started_at,
                duration_ms,
                objective,
                request_mode,
                status,
                memory_count,
                critic_status,
                warning_count
            )
            VALUES (
                :execution_id,
                :started_at,
                :duration_ms,
                :objective,
                :request_mode,
                :status,
                :memory_count,
                :critic_status,
                :warning_count
            )
        """, execution)

        connection.executemany("""
            INSERT INTO telemetry_events (
                span_id,
                execution_id,
                parent_span_id,
                component,
                started_at,
                duration_ms,
                status,
                error_type
            )
            VALUES (
                :span_id,
                :execution_id,
                :parent_span_id,
                :component,
                :started_at,
                :duration_ms,
                :status,
                :error_type
            )
        """, events)


def get_recent_executions(
    limit: int = 100
) -> list[dict]:
    """Return newest executions first; reject nonpositive or non-integer limits."""
    if type(limit) is not int or limit < 1:

        raise ValueError("Invalid execution limit.")

    with open_telemetry_database() as connection:

        rows = connection.execute("""
            SELECT *
            FROM executions
            ORDER BY started_at DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def get_execution_trace(
    execution_id: str
) -> list[dict]:
    """Return an execution's span events in chronological start-time order."""
    with open_telemetry_database() as connection:

        rows = connection.execute("""
            SELECT *
            FROM telemetry_events
            WHERE execution_id = ?
            ORDER BY started_at ASC
        """, (execution_id,)).fetchall()

        return [dict(row) for row in rows]


def calculate_percentile(
    values: list[float],
    percentile: float
) -> float | None:
    """Calculate a nearest-rank percentile in (0, 100], or None for no samples."""
    if not 0 < percentile <= 100:

        raise ValueError("Invalid percentile.")

    if not values:

        return None

    ordered = sorted(values)

    # Nearest-rank percentile method.

    index = math.ceil(
        percentile / 100 * len(ordered)
    ) - 1

    return round(ordered[index], 3)


def percentage(
    numerator: int,
    denominator: int
) -> float | None:
    """Return a two-decimal percentage, or None when no denominator exists."""
    if denominator == 0:

        return None

    return round(
        numerator / denominator * 100,
        2
    )


def get_operational_metrics() -> dict:
    """Aggregate intelligence reliability, memory selection, and latency.

    Completed-with-warning executions count as successful. Memory-only requests
    are excluded, and rates/latencies without samples are reported as None.
    """
    with open_telemetry_database() as connection:

        executions = [
            dict(row)
            for row in connection.execute("""
                SELECT *
                FROM executions
                WHERE request_mode = 'intelligence'
            """).fetchall()
        ]

    # Memory-only operations are excluded from
    # intelligence execution reliability.

    executions = [
        item for item in executions
        if item["status"] != "memory_processed"
    ]

    total = len(executions)

    successful = sum(
        item["status"] in (
            "completed",
            "completed_with_warnings"
        )
        for item in executions
    )

    failed = sum(
        item["status"] == "failed"
        for item in executions
    )

    warning_executions = sum(
        item["status"] == "completed_with_warnings"
        for item in executions
    )

    memory_used = sum(
        item["memory_count"] > 0
        for item in executions
    )

    durations = [
        item["duration_ms"]
        for item in executions
    ]

    return {
        "total_executions": total,

        "successful_executions": successful,

        "failed_executions": failed,

        "warning_executions": warning_executions,

        "reliability_pct": percentage(
            successful,
            total
        ),

        "failure_rate_pct": percentage(
            failed,
            total
        ),

        "memory_utilization_pct": percentage(
            memory_used,
            total
        ),

        "average_latency_ms": (
            round(mean(durations), 3)
            if durations else None
        ),

        "p50_latency_ms": (
            round(median(durations), 3)
            if durations else None
        ),

        "p95_latency_ms": calculate_percentile(
            durations,
            95
        )
    }


def get_agent_metrics() -> list[dict]:
    """Aggregate spans by component, ordered by average latency descending.

    Reliability includes warning outcomes but excludes skipped invocations from
    its denominator. Nested spans are measured independently, not summed.
    """
    with open_telemetry_database() as connection:

        rows = connection.execute("""
            SELECT
                component,
                COUNT(*) AS invocations,

                SUM(
                    CASE WHEN status = 'completed'
                    THEN 1 ELSE 0 END
                ) AS completed,

                SUM(
                    CASE WHEN status =
                        'completed_with_warnings'
                    THEN 1 ELSE 0 END
                ) AS warnings,

                SUM(
                    CASE WHEN status = 'failed'
                    THEN 1 ELSE 0 END
                ) AS failed,

                SUM(
                    CASE WHEN status = 'skipped'
                    THEN 1 ELSE 0 END
                ) AS skipped,

                AVG(duration_ms) AS average_latency_ms

            FROM telemetry_events

            GROUP BY component

            ORDER BY average_latency_ms DESC
        """).fetchall()

    metrics = []

    for row in rows:

        item = dict(row)

        eligible = (
            item["invocations"] - item["skipped"]
        )

        successful = (
            item["completed"] + item["warnings"]
        )

        item["reliability_pct"] = percentage(
            successful,
            eligible
        )

        item["average_latency_ms"] = round(
            item["average_latency_ms"],
            3
        )

        metrics.append(item)

    return metrics
