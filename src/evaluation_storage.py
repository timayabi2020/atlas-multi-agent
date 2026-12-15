"""Store versioned structural evaluations alongside execution telemetry.

Evaluations share telemetry.db and reference an existing execution. Historical
aggregates separate objectives and methodology versions to avoid mixed scores.
"""

import json

from statistics import mean

from evaluation_engine import EvaluationResult

from telemetry_storage import (
    open_telemetry_database
)


METRIC_FIELDS = (

    "task_completion",

    "evidence_coverage",

    "evidence_completeness",

    "citation_validity",

    "recommendation_citation_coverage",

    "recommendation_completeness",

    "critic_acceptance",

    "overall_score"
)


def initialize_evaluations(connection):
    """Create the version-keyed evaluation table on the supplied connection."""
    connection.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (

            execution_id TEXT NOT NULL,

            evaluation_version TEXT NOT NULL,

            objective TEXT NOT NULL,

            overall_score REAL NOT NULL,

            evaluation_json TEXT NOT NULL,

            PRIMARY KEY (
                execution_id,
                evaluation_version
            ),

            FOREIGN KEY (execution_id)
                REFERENCES executions(execution_id)
                ON DELETE CASCADE
        )
    """)


def save_evaluation(
    execution_id: str,
    evaluation: EvaluationResult
):
    """Insert or update an execution's score for one evaluation version.

    The referenced execution must already exist. Other methodology versions
    remain intact; database errors propagate to the application boundary.
    """
    with open_telemetry_database() as connection:

        initialize_evaluations(connection)

        connection.execute("""
            INSERT INTO evaluations (

                execution_id,

                evaluation_version,

                objective,

                overall_score,

                evaluation_json
            )

            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT (
                execution_id,
                evaluation_version
            )

            DO UPDATE SET

                objective = excluded.objective,

                overall_score =
                    excluded.overall_score,

                evaluation_json =
                    excluded.evaluation_json
        """, (

            execution_id,

            evaluation["evaluation_version"],

            evaluation["objective"],

            evaluation["overall_score"],

            json.dumps(evaluation)
        ))


def get_recent_evaluations(
    limit: int = 100
) -> list[dict]:
    """Return newest evaluations with execution timestamps and statuses."""
    if type(limit) is not int or limit < 1:

        raise ValueError(
            "Invalid evaluation limit."
        )

    with open_telemetry_database() as connection:

        initialize_evaluations(connection)

        rows = connection.execute("""
            SELECT

                ev.execution_id,

                ev.evaluation_json,

                ex.started_at,

                ex.status

            FROM evaluations ev

            JOIN executions ex

                ON ev.execution_id =
                   ex.execution_id

            ORDER BY ex.started_at DESC

            LIMIT ?
        """, (limit,)).fetchall()

    return [

        {
            "execution_id": row["execution_id"],

            "started_at": row["started_at"],

            "execution_status": row["status"],

            **json.loads(
                row["evaluation_json"]
            )
        }

        for row in rows
    ]


def get_evaluation_metrics(
    objective: str = "strategy",
    evaluation_version: str = "1.0"
) -> dict:
    """Average available metrics for one objective and evaluation version.

    None-valued metrics are excluded from their own sample counts; no samples
    yields None rather than a misleading zero score.
    """
    if objective not in (
        "research",
        "analysis",
        "strategy"
    ):

        raise ValueError(
            "Invalid evaluation objective."
        )

    with open_telemetry_database() as connection:

        initialize_evaluations(connection)

        rows = connection.execute("""
            SELECT evaluation_json

            FROM evaluations

            WHERE objective = ?

              AND evaluation_version = ?
        """, (
            objective,
            evaluation_version
        )).fetchall()

    evaluations = [

        json.loads(row["evaluation_json"])

        for row in rows
    ]

    metrics = {}

    for field in METRIC_FIELDS:

        scores = [

            evaluation[field]

            for evaluation in evaluations

            if evaluation[field] is not None
        ]

        metrics[field] = {

            "average_score": (

                round(mean(scores), 2)

                if scores else None
            ),

            "sample_count": len(scores)
        }

    return {

        "objective": objective,

        "evaluation_version":
            evaluation_version,

        "total_evaluations":
            len(evaluations),

        "metrics": metrics
    }
