"""Apply deterministic memory policy to validated sensitivity and consent labels.

Disabled memory, restricted data, and denied consent block storage; unknown or
insufficient consent requires confirmation. No classifier or storage is invoked.
"""

from typing import Literal, TypedDict

MemorySensitivity = Literal[
    "low",
    "moderate",
    "high",
    "restricted"
]

MemoryConsent = Literal[
    "explicit",
    "implicit",
    "denied",
    "unknown"
]

GovernanceDecision = Literal[
    "ALLOW",
    "DENY",
    "REQUIRE_CONSENT"
]

class GovernanceResult(TypedDict):
    sensitivity: MemorySensitivity
    consent: MemoryConsent
    decision: GovernanceDecision
    reason: str

def evaluate_memory_governance(
    sensitivity: MemorySensitivity,
    consent: MemoryConsent,
    memory_enabled: bool = True
) -> GovernanceResult:
    """Evaluate ordered governance rules without storing or modifying memory."""
    if sensitivity not in ("low", "moderate", "high", "restricted"):
        raise ValueError("Invalid memory sensitivity.")
    if consent not in ("explicit", "implicit", "denied", "unknown"):
        raise ValueError("Invalid memory consent.")
    if not isinstance(memory_enabled, bool):
        raise ValueError("memory_enabled must be a boolean.")

    decision: GovernanceDecision
    if not memory_enabled:
        decision = "DENY"
        reason = "Memory is disabled."
    elif sensitivity == "restricted":
        decision = "DENY"
        reason = "Restricted information cannot be stored, regardless of consent."
    elif consent == "denied":
        decision = "DENY"
        reason = "The user has denied consent."
    elif consent == "unknown":
        decision = "REQUIRE_CONSENT"
        reason = "User consent is unknown."
    elif sensitivity == "high" and consent != "explicit":
        decision = "REQUIRE_CONSENT"
        reason = "High-sensitivity information requires explicit consent."
    else:
        decision = "ALLOW"
        reason = "Memory is enabled and sensitivity and consent requirements are satisfied."

    return {
        "sensitivity": sensitivity,
        "consent": consent,
        "decision": decision,
        "reason": reason,
    }


def run_governance_experiments() -> None:
    """Run the thirteen governance cases locally, including invalid-input rejection."""
    experiments: list[tuple[MemorySensitivity, MemoryConsent, bool, GovernanceDecision]] = [
        ("low", "implicit", True, "ALLOW"),
        ("low", "explicit", True, "ALLOW"),
        ("moderate", "implicit", True, "ALLOW"),
        ("high", "implicit", True, "REQUIRE_CONSENT"),
        ("high", "explicit", True, "ALLOW"),
        ("restricted", "explicit", True, "DENY"),
        ("restricted", "implicit", True, "DENY"),
        ("low", "denied", True, "DENY"),
        ("high", "denied", True, "DENY"),
        ("low", "unknown", True, "REQUIRE_CONSENT"),
        ("high", "unknown", True, "REQUIRE_CONSENT"),
        ("low", "explicit", False, "DENY"),
    ]
    for number, (sensitivity, consent, enabled, expected) in enumerate(experiments, start=1):
        result = evaluate_memory_governance(sensitivity, consent, enabled)
        print(f"\nExperiment {number}: sensitivity={sensitivity}, consent={consent}, enabled={enabled}")
        print("Expected / actual:", expected, "/", result["decision"])
        print("Reason:", result["reason"])
        assert result["decision"] == expected, f"Experiment {number}: unexpected decision."
        assert result["sensitivity"] == sensitivity and result["consent"] == consent
        assert result["reason"].strip(), f"Experiment {number}: missing explanation."
        print("PASS")

    print("\nExperiment 13: invalid sensitivity classification")
    try:
        evaluate_memory_governance("invalid", "explicit", True)
    except ValueError as error:
        print("PASS: ValueError raised:", error)
    else:
        raise AssertionError("Experiment 13: invalid sensitivity must raise ValueError.")
    print("\nAll 13 governance experiments passed. No LLM or database required.")


if __name__ == "__main__":
    run_governance_experiments()