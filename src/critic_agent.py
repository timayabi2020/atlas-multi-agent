"""Perform deterministic structural and source-provenance checks on strategies.

Acceptance means the configured checks passed, not that source claims or
recommendations have been independently verified as factually correct.
"""

from typing import TypedDict, Literal
from telemetry import trace_operation


CriticStatus = Literal[
    "passed",
    "passed_with_warnings",
    "failed"
]

IssueSeverity = Literal[
    "error",
    "warning"
]


# recommendation identifies an affected recommendation, not a proposed remedy.
class CriticIssue(TypedDict):
    code: str
    severity: IssueSeverity
    message: str
    recommendation: str | None


class CriticResult(TypedDict):
    status: CriticStatus
    checks_performed: int
    error_count: int
    warning_count: int
    issues: list[CriticIssue]


@trace_operation("critic")
def run_critic(
    research_result: dict,
    strategy_result: dict,
    supplied_source_urls: list[str] | None = None
) -> CriticResult:
    """Check required content, priorities, and citations without model calls.

    When supplied_source_urls is present, accepted citations must also belong
    to the budgeted strategy input. Missing provenance is reported as a warning.
    Inputs are expected to follow the agents' validated result shapes.
    """
    issues: list[CriticIssue] = []
    checks_performed = 0

    def check(
        condition: bool,
        code: str,
        severity: IssueSeverity,
        message: str,
        recommendation: str | None = None
    ) -> None:

        nonlocal checks_performed

        checks_performed += 1

        if not condition:
            issues.append({
                "code": code,
                "severity": severity,
                "message": message,
                "recommendation": recommendation
            })

    # 1. Validate upstream execution statuses

    check(
        research_result.get("status") in (
            "completed",
            "completed_with_search_errors"
        ),
        "INVALID_RESEARCH_STATUS",
        "error",
        "Research did not complete successfully."
    )

    check(
        strategy_result.get("status") == "completed",
        "INVALID_STRATEGY_STATUS",
        "error",
        "Strategy did not complete successfully."
    )

    # 2. Validate research evidence

    evidence = research_result.get("evidence", [])

    valid_sources = {
        item["url"].strip()
        for item in evidence
        if isinstance(item.get("url"), str)
        and item["url"].strip()
    }

    if supplied_source_urls is not None:
        valid_sources.intersection_update(
            supplied_source_urls
        )

    check(
        bool(valid_sources),
        "MISSING_EVIDENCE",
        "error",
        "No usable source URLs were supplied."
    )

    check(
        supplied_source_urls is not None,
        "UNVERIFIED_CONTEXT_COVERAGE",
        "warning",
        "Exact sources supplied to the Strategy "
        "Agent were not recorded."
    )

    # 3. Validate research limitations

    check(
        research_result.get("status")
        != "completed_with_search_errors",
        "PARTIAL_RESEARCH",
        "warning",
        "Research completed with search errors."
    )

    # 4. Validate strategy completeness

    check(
        bool(
            strategy_result.get(
                "executive_summary", ""
            ).strip()
        ),
        "MISSING_EXECUTIVE_SUMMARY",
        "error",
        "Executive summary is missing."
    )

    recommendations = strategy_result.get(
        "recommendations", []
    )

    check(
        bool(recommendations),
        "MISSING_RECOMMENDATIONS",
        "error",
        "No strategic recommendations generated."
    )

    priority_order = {
        "high": 0,
        "medium": 1,
        "low": 2
    }

    priorities = []
    seen_titles = set()

    # 5. Validate individual recommendations

    for index, recommendation in enumerate(
        recommendations, 1
    ):

        title = recommendation.get(
            "title", ""
        ).strip()

        label = title or f"Recommendation {index}"

        check(
            bool(title),
            "MISSING_TITLE",
            "error",
            "Recommendation title is missing.",
            label
        )

        normalized_title = title.casefold()

        check(
            normalized_title not in seen_titles,
            "DUPLICATE_RECOMMENDATION",
            "warning",
            "Recommendation title is duplicated.",
            label
        )

        seen_titles.add(normalized_title)

        # Validate description and rationale

        for field in ("description", "rationale"):

            check(
                bool(
                    recommendation.get(
                        field, ""
                    ).strip()
                ),
                f"MISSING_{field.upper()}",
                "error",
                f"Recommendation {field} is missing.",
                label
            )

        # Validate source references

        supporting_sources = recommendation.get(
            "supporting_sources", []
        )

        check(
            bool(supporting_sources),
            "UNSUPPORTED_RECOMMENDATION",
            "error",
            "Recommendation has no supporting sources.",
            label
        )

        for source in supporting_sources:

            check(
                source.strip() in valid_sources,
                "UNKNOWN_SOURCE",
                "error",
                f"Source not found in available "
                f"evidence: {source}",
                label
            )

        # Validate success metrics

        check(
            any(
                metric.strip()
                for metric in recommendation.get(
                    "success_metrics", []
                )
            ),
            "MISSING_SUCCESS_METRICS",
            "warning",
            "Recommendation has no success metrics.",
            label
        )

        # Validate risks

        check(
            any(
                risk.strip()
                for risk in recommendation.get(
                    "risks", []
                )
            ),
            "MISSING_RISKS",
            "warning",
            "Recommendation has no documented risks.",
            label
        )

        # Validate priority

        priority = recommendation.get("priority")

        check(
            priority in priority_order,
            "INVALID_PRIORITY",
            "error",
            f"Invalid priority: {priority}",
            label
        )

        if priority in priority_order:
            priorities.append(
                priority_order[priority]
            )

    # 6. Validate recommendation ordering

    check(
        priorities == sorted(priorities),
        "INCORRECT_PRIORITY_ORDER",
        "warning",
        "Recommendations are not ordered from "
        "high to low priority."
    )

    # 7. Generate final verification result

    error_count = sum(
        issue["severity"] == "error"
        for issue in issues
    )

    warning_count = sum(
        issue["severity"] == "warning"
        for issue in issues
    )

    status: CriticStatus = "passed"

    if error_count:
        status = "failed"

    elif warning_count:
        status = "passed_with_warnings"

    return {
        "status": status,
        "checks_performed": checks_performed,
        "error_count": error_count,
        "warning_count": warning_count,
        "issues": issues
    }
