"""Choose value-based memory operations without accessing storage.

Exact matches are no-ops even when metadata changes. Semantic interpretation
and governance belong to separate layers before any operation is persisted.
"""

from typing import TypedDict, Literal
MemoryOperation = Literal[
    "CREATE",
    "UPDATE",
    "NO_OP",
    "CONFLICT"
]
class MemoryResolution(TypedDict):
    operation: MemoryOperation
    reason: str

def resolve_memory(
        existing_memory: dict | None,
        incoming_memory: dict,
        explicit_correction: bool = False
) -> MemoryResolution:
    """Propose create, no-op, update, or conflict from the two memory values.

    Only an explicit correction permits a differing value to update directly.
    Inputs must contain a value when present; this function does not validate
    identity, consent, or retention eligibility.
    """
    print("Resolving memory with existing_memory:", existing_memory, "incoming_memory:", incoming_memory, "explicit_correction:", explicit_correction)
    if existing_memory is None:
        return {"operation": "CREATE", "reason": "No existing memory."}
    if existing_memory["value"] == incoming_memory["value"]:
        return {"operation": "NO_OP", "reason": "Memory values match; metadata differences do not require an update."}
    if explicit_correction:
        return {"operation": "UPDATE", "reason": "Explicit correction provided."}
    return {"operation": "CONFLICT", "reason": "Incoming memory conflicts with existing memory."}


if __name__ == "__main__":

    experiments: list[tuple[str | None, str, bool, MemoryOperation]] = [
        (None, "Python", False, "CREATE"),
        ("Python", "Python", False, "NO_OP"),
        ("Python", "Java", False, "CONFLICT"),
        ("Python", "Java", True, "UPDATE"),
        ("Python", "Python", True, "NO_OP"),
    ]
    for number, (existing, incoming, correction, expected) in enumerate(experiments, start=1):
        print(f"\nExperiment {number} - {expected}")
        existing_memory = None if existing is None else {
            "value": existing,
            "evidence": f"I prefer {existing}.",
        }
        incoming_memory = {
            "value": incoming,
            "evidence": f"{incoming} is my favourite language.",
        }
        result = resolve_memory(
            existing_memory,
            incoming_memory,
            explicit_correction=correction,
        )
        print("Operation:", result["operation"])
        print("Reason:", result["reason"])
        assert result["operation"] == expected, (
            f"Experiment {number}: expected {expected}, got {result['operation']}"
        )
        print("PASS")

    print(f"\nAll {len(experiments)} memory resolution experiments passed.")