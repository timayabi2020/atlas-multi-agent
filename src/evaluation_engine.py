"""Score workflow structure deterministically without making model requests.

Metrics measure completion, evidence shape, source provenance, and verification.
They do not judge semantic correctness or establish factual accuracy.
"""

from typing import TypedDict

from urllib.parse import urlparse


EVALUATION_VERSION = "1.0"

TARGET_EVIDENCE_SOURCES = 5


# None means a metric is unavailable/inapplicable, not a score of zero.
class EvaluationResult(TypedDict):

    evaluation_version: str

    objective: str

    task_completion: float

    evidence_coverage: float | None

    evidence_completeness: float | None

    citation_validity: float | None

    recommendation_citation_coverage: float | None

    recommendation_completeness: float | None

    critic_acceptance: float | None

    overall_score: float

    evaluated_metrics: int

    details: dict


def calculate_score(
    numerator: int,
    denominator: int
) -> float | None:
    """Return a percentage capped at 100, or None for a zero denominator."""
    if denominator == 0:

        return None

    return round(
        min(numerator / denominator, 1) * 100,
        2
    )


def is_nonempty_text(value) -> bool:
    """Accept only strings containing at least one non-whitespace character."""
    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def is_valid_url(value) -> bool:
    """Check HTTP(S) URL shape without fetching or verifying the source."""
    if not is_nonempty_text(value):

        return False

    try:

        parsed = urlparse(value.strip())

        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.hostname)
        )

    except ValueError:

        return False


def is_nonempty_text_list(value) -> bool:
    """Require a nonempty list whose every item is nonblank text."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            is_nonempty_text(item)
            for item in value
        )
    )


def evaluate_task_completion(
    workflow: dict,
    objective: str
) -> float:
    """Score accepted statuses for the stages required by a workflow objective."""
    required_stages = ["research"]

    if objective in ("analysis", "strategy"):

        required_stages.append("analysis")

    if objective == "strategy":

        required_stages.extend([
            "strategy",
            "critic"
        ])

    accepted_statuses = {
        "research": (
            "completed",
            "completed_with_search_errors"
        ),

        "analysis": ("completed",),

        "strategy": ("completed",),

        "critic": (
            "passed",
            "passed_with_warnings"
        )
    }

    completed = sum(

        workflow.get(stage, {}).get("status")
        in accepted_statuses[stage]

        for stage in required_stages
    )

    return calculate_score(
        completed,
        len(required_stages)
    )


def evaluate_workflow(
    workflow: dict,
    objective: str
) -> EvaluationResult:
    """Evaluate validated workflow results using applicable structural metrics.

    Citation credit requires provenance from the actual strategy input. Overall
    scores cannot exceed stage completion, and missing strategy verification or
    citation prerequisites caps the result below 50. Invalid objectives raise.
    """
    if objective not in (
        "research",
        "analysis",
        "strategy"
    ):

        raise ValueError(
            "Invalid evaluation objective."
        )

    research = workflow.get("research") or {}

    strategy = workflow.get("strategy") or {}

    critic = workflow.get("critic") or {}

    evidence = research.get("evidence", [])

    recommendations = strategy.get(
        "recommendations", []
    )

    # 1. Task completion

    task_completion = evaluate_task_completion(
        workflow,
        objective
    )

    # 2. Evidence coverage

    evidence_urls = {
        item["url"].strip()

        for item in evidence

        if is_valid_url(item.get("url"))
    }

    evidence_coverage = calculate_score(
        len(evidence_urls),
        TARGET_EVIDENCE_SOURCES
    )

    # 3. Evidence completeness

    complete_evidence = sum(

        is_nonempty_text(item.get("title"))

        and is_valid_url(item.get("url"))

        and is_nonempty_text(item.get("snippet"))

        for item in evidence
    )

    evidence_completeness = calculate_score(
        complete_evidence,
        len(evidence)
    )

    # Strategy-specific metrics are not applicable
    # to research-only or analysis-only objectives.

    citation_validity = None

    recommendation_citation_coverage = None

    recommendation_completeness = None

    critic_acceptance = None

    total_citations = 0

    valid_citations = 0

    cited_recommendations = 0

    complete_recommendations = 0

    provenance_available = False

    if objective == "strategy":

        # Validate citations against the evidence
        # actually supplied to the Strategy Agent.

        supplied_urls = strategy.get(
            "supplied_source_urls"
        )

        provenance_available = isinstance(
            supplied_urls,
            list
        )

        allowed_urls = (

            evidence_urls.intersection({
                url.strip()

                for url in supplied_urls

                if is_valid_url(url)
            })

            if provenance_available

            else set()
        )

        for recommendation in recommendations:

            sources = recommendation.get(
                "supporting_sources", []
            )

            total_citations += len(sources)

            valid_sources = [

                source

                for source in sources

                if (
                    is_valid_url(source)
                    and source.strip() in allowed_urls
                )
            ]

            valid_citations += len(valid_sources)

            if valid_sources:

                cited_recommendations += 1

            # 4. Recommendation completeness

            complete = (

                all(
                    is_nonempty_text(
                        recommendation.get(field)
                    )

                    for field in (
                        "title",
                        "description",
                        "rationale"
                    )
                )

                and recommendation.get("priority")
                in ("high", "medium", "low")

                and recommendation.get("time_horizon")
                in (
                    "short_term",
                    "medium_term",
                    "long_term"
                )

                and is_nonempty_text_list(
                    recommendation.get(
                        "success_metrics"
                    )
                )

                and is_nonempty_text_list(
                    recommendation.get("risks")
                )
            )

            if complete:

                complete_recommendations += 1

        if provenance_available:

            citation_validity = calculate_score(
                valid_citations,
                total_citations
            )

            recommendation_citation_coverage = (
                calculate_score(
                    cited_recommendations,
                    len(recommendations)
                )
            )

        recommendation_completeness = (
            calculate_score(
                complete_recommendations,
                len(recommendations)
            )
        )

        # 5. Critic acceptance

        critic_status = critic.get("status")

        if critic_status in (
            "passed",
            "passed_with_warnings"
        ):

            critic_acceptance = 100.0

        elif critic_status == "failed":

            critic_acceptance = 0.0

    # 6. Aggregate applicable metrics

    metrics = [

        task_completion,

        evidence_coverage,

        evidence_completeness,

        citation_validity,

        recommendation_citation_coverage,

        recommendation_completeness,

        critic_acceptance
    ]

    applicable_metrics = [

        score

        for score in metrics

        if score is not None
    ]

    overall_score = round(

        sum(applicable_metrics)
        / len(applicable_metrics),

        2
    )

    # An incomplete workflow must not receive
    # a higher overall score than its completion rate.

    overall_score = min(
        overall_score,
        task_completion
    )

    # Missing or rejected strategy verification
    # must not produce a passing-looking score.

    if objective == "strategy":

        if (
            critic_acceptance != 100.0
            or not provenance_available
            or not recommendations
            or not total_citations
        ):

            overall_score = min(
                overall_score,
                49.0
            )

    return {

        "evaluation_version": EVALUATION_VERSION,

        "objective": objective,

        "task_completion": task_completion,

        "evidence_coverage": evidence_coverage,

        "evidence_completeness":
            evidence_completeness,

        "citation_validity": citation_validity,

        "recommendation_citation_coverage":
            recommendation_citation_coverage,

        "recommendation_completeness":
            recommendation_completeness,

        "critic_acceptance": critic_acceptance,

        "overall_score": overall_score,

        "evaluated_metrics": len(
            applicable_metrics
        ),

        "details": {

            "evidence_records": len(evidence),

            "unique_evidence_sources":
                len(evidence_urls),

            "target_evidence_sources":
                TARGET_EVIDENCE_SOURCES,

            "complete_evidence_records":
                complete_evidence,

            "recommendations":
                len(recommendations),

            "total_citations":
                total_citations,

            "valid_citations":
                valid_citations,

            "cited_recommendations":
                cited_recommendations,

            "complete_recommendations":
                complete_recommendations,

            "provenance_available":
                provenance_available
        }
    }
