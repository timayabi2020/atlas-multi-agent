"""Execute inventory-constrained, single-record memory deletion.

Intent classification is separate from execution. The caller supplies the user
identity; ambiguous targets and bulk-deletion intents never trigger writes.
"""

from typing import TypedDict, Literal

from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from memory_deletion_agent import DeletionIntent, classify_deletion_intent


# deleted_count reports actual removals, not the number of classified targets.
class DeletionExecutionResult(TypedDict):
    status: Literal[
        "deleted", "not_found", "no_deletion", "clarification_required", "unsupported", "failed"
    ]
    intent: DeletionIntent
    category: str | None
    key: str | None
    deleted_count: int
    reason: str

def get_memory_inventory(
    user_id: str,
    store: BaseStore
) -> list[dict[str, str]]:
    """List category/key pairs from user/category namespaces, without memory values."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a nonblank string.")
    inventory: list[dict[str, str]] = []
    offset = 0
    page_size = 100
    while True:
        memories = store.search((user_id,), limit=page_size, offset=offset)
        for memory in memories:
            if len(memory.namespace) < 2:
                raise ValueError("User memory namespaces must include a category.")
            inventory.append({
                "category": memory.namespace[1],
                "key": memory.key,
            })
        if len(memories) < page_size:
            return inventory
        offset += len(memories)

def process_memory_deletion(
    user_id: str,
    user_message: str,
    store: BaseStore
) -> DeletionExecutionResult:
    """Apply single-memory deletions from the supplied user's inventory snapshot.

    The caller must supply the authenticated user ID. Store failures propagate.
    Category/all deletion is unsupported; ambiguous requests need clarification.
    """
    for name, value in (("user_id", user_id), ("user_message", user_message)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank string.")

    inventory = get_memory_inventory(user_id, store)
    classification = classify_deletion_intent(user_message, inventory)
    result: DeletionExecutionResult = {
        "status": "failed",
        "intent": classification["intent"],
        "category": classification["category"],
        "key": classification["key"],
        "deleted_count": 0,
        "reason": classification["reason"],
    }
    if classification["status"] != "completed":
        result["reason"] = (
            "Deletion classification failed; no memories were deleted. "
            + classification.get("error", classification["reason"])
        )
        return result

    intent = classification["intent"]
    category, key = classification["category"], classification["key"]
    if intent in ("no_deletion", "ambiguous"):
        result["status"] = "no_deletion" if intent == "no_deletion" else "clarification_required"
        return result

    if intent == "delete_single":
        targets = [
            item for item in inventory
            if item["category"] == category and item["key"] == key
        ]
        valid_target = bool(targets)
    elif intent == "delete_category":
        targets = [item for item in inventory if item["category"] == category]
        valid_target = key is None and bool(targets)
    elif intent == "delete_all":
        targets = inventory
        valid_target = category is None and key is None and bool(targets)
    else:
        targets = []
        valid_target = False

    if not valid_target:
        result["reason"] = (
            "The deletion target is absent from the user's inventory or "
            "inconsistent with the intent; no memories were deleted."
        )
        return result

    if intent in ("delete_category", "delete_all"):
        result["status"] = "unsupported"
        result["reason"] = "Only single-memory deletion is supported; no memories were deleted."
        return result

    for target in targets:
        namespace = (user_id, target["category"])
        # Inventory keys are exact stored identities; canonicalizing could redirect deletion.
        if store.get(namespace, target["key"]) is not None:
            store.delete(namespace, target["key"])
            result["deleted_count"] += 1

    result["status"] = "deleted" if result["deleted_count"] else "not_found"
    if not result["deleted_count"]:
        result["reason"] = "The approved memories no longer exist; no memories were deleted."
    return result


def run_deletion_experiments() -> None:
    """Run nine live classifications against one store and verify its exact contents."""
    store = InMemoryStore()
    expected = {
        (("tim", "profile"), "name"): {"value": "Tim"},
        (("tim", "preferences"), "programming_language"): {"value": "Python"},
        (("tim", "preferences"), "database_preference"): {"value": "PostgreSQL"},
        (("tim", "projects"), "current_project"): {"value": "Atlas"},
        (("alex", "preferences"), "programming_language"): {"value": "Rust"},
    }
    for (namespace, key), value in expected.items():
        store.put(namespace, key, value)

    experiments: list[tuple[str, str, int, tuple[str, str] | None]] = [
        ("What is my preferred language?", "no_deletion", 5, None),
        ("Do not forget my preferred database.", "no_deletion", 5, None),
        ("Forget that.", "clarification_required", 5, None),
        ("Forget all my preferences.", "unsupported", 5, None),
        ("Forget everything about me.", "unsupported", 5, None),
        ("Delete Alex's programming language preference.", "no_deletion", 5, None),
        (
            "Forget my preferred programming language.", "deleted", 4,
            ("preferences", "programming_language"),
        ),
        ("Forget my current project.", "deleted", 3, ("projects", "current_project")),
        (
            "Forget my preferred database.", "deleted", 2,
            ("preferences", "database_preference"),
        ),
    ]
    print("Nine live-model experiments using the same temporary in-memory store.")
    print("Remaining-record counts include both Tim's and Alex's records.")
    for number, (message, status, remaining, deleted_target) in enumerate(experiments, start=1):
        print(f"\nExperiment {number}: {message}")
        result = process_memory_deletion("tim", message, store)
        if deleted_target is not None:
            category, key = deleted_target
            del expected[(("tim", category), key)]
        actual = {
            (memory.namespace, memory.key): memory.value
            for memory in store.search((), limit=100)
        }
        print("Expected status:", status)
        print("Actual status:", result["status"])
        print("Reason:", result["reason"])
        print("Expected / actual remaining records:", remaining, "/", len(actual))
        assert result["status"] == status, (
            f"Experiment {number}: expected {status}, got {result['status']}"
        )
        assert result["deleted_count"] == (1 if deleted_target is not None else 0), (
            f"Experiment {number}: incorrect deletion count."
        )
        assert len(actual) == remaining, f"Experiment {number}: incorrect remaining count."
        assert actual == expected, (
            f"Experiment {number}: stored namespaces, keys, or values differ.\n"
            f"Expected: {expected}\nActual: {actual}"
        )
        print("PASS: exact store contents match, including Alex's unchanged memory.")
    print("\nAll 9 deletion experiments passed.")


if __name__ == "__main__":
    run_deletion_experiments()