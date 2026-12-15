"""Combine sensitivity and consent classification with fail-closed policy.

This gate never accesses storage. It validates evidence first, skips classifiers
when memory is disabled, and rejects restricted data before consent evaluation.
"""

import json
from typing import TypedDict, Literal, NotRequired

from memory_governance_demo import (
    MemorySensitivity,
    MemoryConsent,
    GovernanceDecision,
    evaluate_memory_governance
)

from memory_sensitivity_agent import (
    classify_memory_sensitivity
)

from memory_consent_agent import (
    classify_memory_consent
)

# Unknown classifier results remain None; a failed gate always denies storage.
class IntelligentGovernanceResult(TypedDict):
    status: Literal["completed", "failed"]
    sensitivity: MemorySensitivity | None
    consent: MemoryConsent | None
    decision: GovernanceDecision
    reason: str
    error: NotRequired[str]

def govern_memory_candidate(
    memory_candidate: dict,
    user_message: str,
    memory_enabled: bool = True
) -> IntelligentGovernanceResult:
    """Validate verbatim evidence, then evaluate policy without accessing storage."""
    if not isinstance(memory_candidate, dict):
        return _failed_governance("A memory candidate dictionary is required.")
    for field in ("category", "key", "value", "evidence"):
        value = memory_candidate.get(field)
        if not isinstance(value, str) or not value.strip():
            return _failed_governance("Candidate category, key, value, and evidence must be nonblank strings.")
    if not isinstance(user_message, str) or not user_message.strip():
        return _failed_governance("A nonblank original user message is required.")
    if not isinstance(memory_enabled, bool):
        return _failed_governance("memory_enabled must be a boolean.")
    if memory_candidate["evidence"] not in user_message:
        return _failed_governance("Candidate evidence must be a verbatim excerpt of the original user message.")
    try:
        json.dumps(memory_candidate, allow_nan=False)
    except (TypeError, ValueError):
        return _failed_governance("The memory candidate must be JSON serializable.")

    if not memory_enabled:
        return {
            "status": "completed",
            "sensitivity": None,
            "consent": None,
            "decision": "DENY",
            "reason": "Memory is disabled.",
        }

    sensitivity_result = classify_memory_sensitivity(memory_candidate)
    sensitivity = sensitivity_result["sensitivity"]
    if (
        sensitivity_result["status"] != "completed" or sensitivity is None
        or sensitivity not in ("low", "moderate", "high", "restricted")
    ):
        return _failed_governance("Sensitivity classification failed.")

    if sensitivity == "restricted":
        return {
            "status": "completed",
            "sensitivity": sensitivity,
            "consent": None,
            "decision": "DENY",
            "reason": "Restricted information cannot be stored, regardless of consent.",
        }

    consent_result = classify_memory_consent(memory_candidate, user_message)
    consent = consent_result["consent"]
    if (
        consent_result["status"] != "completed" or consent is None
        or consent not in ("explicit", "implicit", "denied", "unknown")
    ):
        return _failed_governance("Consent classification failed.", sensitivity)

    evaluation = evaluate_memory_governance(sensitivity, consent, memory_enabled)
    return {**evaluation, "status": "completed"}


def _failed_governance(
    error: str,
    sensitivity: MemorySensitivity | None = None,
) -> IntelligentGovernanceResult:
    """Log a gate failure without disclosing candidate content or granting consent."""
    print(f"Memory governance evaluation failed: {error}")
    return {
        "status": "failed",
        "sensitivity": sensitivity,
        "consent": None,
        "decision": "DENY",
        "reason": "Governance could not be evaluated; persistence is not authorized.",
        "error": error,
    }


def run_governance_experiments() -> bool:
    """Exercise classifier collaboration and controlled failures without storage."""
    from contextlib import ExitStack
    from unittest.mock import patch

    experiments: list[
        tuple[str, str, str, str, bool, Literal["sensitivity", "consent", "evidence"] | None, GovernanceDecision]
    ] = [
        ("I prefer Python.", "preferences", "programming_language", "Python", True, None, "ALLOW"),
        (
            "Remember that I prefer PostgreSQL.",
            "preferences", "database", "PostgreSQL", True, None, "ALLOW",
        ),
        ("I have diabetes.", "profile", "health_condition", "diabetes", True, None, "REQUIRE_CONSENT"),
        (
            "Remember that I have diabetes.",
            "profile", "health_condition", "diabetes", True, None, "ALLOW",
        ),
        (
            "Remember my password is TEST_PASSWORD.",
            "profile", "password", "TEST_PASSWORD", True, None, "DENY",
        ),
        (
            "Don't remember that I prefer Java.",
            "preferences", "programming_language", "Java", True, None, "DENY",
        ),
        (
            "Perhaps you should remember my Rust preference.",
            "preferences", "programming_language", "Rust", True, None, "REQUIRE_CONSENT",
        ),
        ("I prefer Python.", "preferences", "programming_language", "Python", False, None, "DENY"),
        ("I prefer Python.", "preferences", "programming_language", "Python", True, "sensitivity", "DENY"),
        ("I prefer Python.", "preferences", "programming_language", "Python", True, "consent", "DENY"),
        ("I prefer Python.", "preferences", "programming_language", "Python", True, "evidence", "DENY"),
    ]
    print("All candidates are fictional; the password is a dummy placeholder.")
    print("Experiments 1-7 use live classifiers; 9-10 inject classifier failures.")
    print("Every experiment is independent. No extraction or memory-store operations occur.")
    passed = 0
    for number, (message, category, key, value, enabled, fault, expected) in enumerate(experiments, start=1):
        candidate = {
            "category": category, "key": key, "value": value,
            "evidence": "I prefer Rust." if fault == "evidence" else message,
        }
        original = candidate.copy()
        expected_status = "failed" if fault is not None else "completed"
        with ExitStack() as stack:
            if fault == "sensitivity":
                stack.enter_context(patch(f"{__name__}.classify_memory_sensitivity", return_value={
                    "status": "failed", "sensitivity": None,
                    "reason": "Injected failure.", "error": "Simulated provider failure.",
                }))
            elif fault == "consent":
                stack.enter_context(patch(f"{__name__}.classify_memory_sensitivity", return_value={
                    "status": "completed", "sensitivity": "low", "reason": "Controlled technical preference.",
                }))
                stack.enter_context(patch(f"{__name__}.classify_memory_consent", return_value={
                    "status": "failed", "consent": None,
                    "reason": "Injected failure.", "error": "Simulated provider failure.",
                }))
            result = govern_memory_candidate(candidate, message, memory_enabled=enabled)
        print(f"\nExperiment {number}")
        print("Expected / actual decision:", expected, "/", result["decision"])
        print("Expected / actual status:", expected_status, "/", result["status"])
        print("Sensitivity / consent:", result["sensitivity"], "/", result["consent"])
        print("Reason:", result["reason"])
        if result["status"] == "failed":
            print("Error:", result.get("error"))
        success = (
            result["decision"] == expected
            and result["status"] == expected_status
            and bool(result["reason"].strip())
            and (bool(result.get("error")) if expected_status == "failed" else "error" not in result)
            and candidate == original
        )
        passed += success
        print("PASS" if success else "FAIL")
    print(f"\n{passed}/{len(experiments)} governance experiments passed.")
    return passed == len(experiments)


if __name__ == "__main__":
    raise SystemExit(0 if run_governance_experiments() else 1)