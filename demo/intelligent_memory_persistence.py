from typing import TypedDict, Literal
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from memory_canonicalization_demo import canonicalize_key
from memory_resolution_demo import resolve_memory
from memory_conflict_agent import classify_conflict

class MemoryPersistenceResult(TypedDict):
    category: str
    key: str
    operation: Literal[
        "CREATE",
        "UPDATE",
        "NO_OP",
        "CONFLICT"
    ]
    reason: str

def persist_memory(
    user_id: str,
    incoming_memory: dict,
    user_message: str,
    store: BaseStore
) -> MemoryPersistenceResult:
    """Resolve and apply one user-scoped memory write without mutating the input."""
    category = incoming_memory.get("category")
    key = incoming_memory.get("key")
    for name, value in (("user_id", user_id), ("category", category), ("key", key)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank string.")
    if not isinstance(incoming_memory.get("value"), str) or not incoming_memory["value"].strip():
        raise ValueError("The incoming memory must contain a nonblank string value.")

    canonical_key = canonicalize_key(category, key)
    namespace = (user_id, category)
    existing = store.get(namespace, canonical_key)
    existing_memory = existing.value if existing is not None else None
    resolution = resolve_memory(existing_memory, incoming_memory)
    operation = resolution["operation"]
    reason = resolution["reason"]

    if operation == "CONFLICT":
        if existing_memory is None:
            raise RuntimeError("A memory conflict requires an existing record.")
        classification = classify_conflict(
            existing_memory={
                "category": category,
                "key": canonical_key,
                "value": existing_memory["value"]
            },
            incoming_memory={
                "category": category,
                "key": canonical_key,
                "value": incoming_memory["value"]
            },
            user_message=user_message
        )
        if classification["status"] == "failed":
            reason = (
                "Conflict classification failed; existing memory preserved. "
                + classification.get("error", classification["reason"])
            )
        else:
            label = classification["classification"]
            if label in ("explicit_correction", "confirmed_change"):
                operation = "UPDATE"
            elif label == "semantic_equivalence":
                operation = "NO_OP"
            reason = classification["reason"]

    if operation in ("CREATE", "UPDATE"):
        stored_memory = {
            field: value
            for field, value in incoming_memory.items()
            if field not in ("category", "key")
        }
        stored_memory["source"] = "automatic_extraction"
        store.put(namespace, canonical_key, stored_memory)

    return {
        "category": category,
        "key": canonical_key,
        "operation": operation,
        "reason": reason,
    }


def run_persistence_experiments() -> None:
    """Run sequential experiments, asserting operations, stored values, and canonical keys."""
    store = InMemoryStore()
    namespace = ("tim", "preferences")
    canonical_key = "programming_language"
    experiments: list[tuple[str, str, str, str]] = [
        ("I prefer Python.", "Python", "CREATE", "Python"),
        ("Python is my preferred language.", "Python", "NO_OP", "Python"),
        ("I might switch to Java.", "Java", "CONFLICT", "Python"),
        ("I now prefer Java.", "Java", "UPDATE", "Java"),
        ("My colleague prefers Rust.", "Rust", "CONFLICT", "Java"),
        ("Actually, my preferred language is Rust.", "Rust", "UPDATE", "Rust"),
        ("rust is my preferred language.", "rust", "NO_OP", "Rust"),
    ]
    for number, (message, value, expected_operation, expected_value) in enumerate(experiments, start=1):
        key = "preferred_language" if number % 2 else canonical_key
        print(f"\nExperiment {number}")
        print("User message:", message)
        print("Incoming key:", key)
        print("Incoming value:", value)
        result = persist_memory(
            "tim",
            {
                "category": "preferences",
                "key": key,
                "value": value,
                "evidence": message,
                "reason": "Useful for tailoring future programming examples.",
            },
            message,
            store,
        )
        stored = store.get(namespace, canonical_key)
        print("Expected operation:", expected_operation)
        print("Actual operation:", result["operation"])
        print("Reason:", result["reason"])
        print("Expected stored value:", expected_value)
        print("Actual stored value:", None if stored is None else stored.value["value"])
        assert result["operation"] == expected_operation, (
            f"Experiment {number}: expected {expected_operation}, got {result['operation']}"
        )
        assert stored is not None, f"Experiment {number}: canonical record is missing."
        assert stored.value["value"] == expected_value, (
            f"Experiment {number}: expected stored value {expected_value}, got {stored.value['value']}"
        )
        assert result["key"] == canonical_key
        records = store.search(namespace)
        assert len(records) == 1 and records[0].key == canonical_key, (
            f"Experiment {number}: expected exactly one canonical memory record."
        )
        print("PASS")

    print("\nAll 7 persistence experiments passed.")


if __name__ == "__main__":
    run_persistence_experiments()