from typing import TypedDict, Literal
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from memory_canonicalization_demo import canonicalize_key

class DeletionResult(TypedDict):
    status: Literal["deleted", "not_found"]
    category: str | None
    key: str
    reason: str

def delete_memory(
        user_id: str,
        category: str,
        key: str,
        store: BaseStore,
) -> DeletionResult:
    """Delete a user-scoped canonical key; report absence without changing other records."""
    for name, value in (("user_id", user_id), ("category", category), ("key", key)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank string.")
    canonical_key = canonicalize_key(category, key)
    namespace = (user_id, category)
    memory = store.get(namespace, canonical_key)
    if memory is None:
        return {
            "status": "not_found",
            "category": category,
            "key": canonical_key,
            "reason": "Memory not found."
        }
    store.delete(namespace, canonical_key)
    return {
        "status": "deleted",
        "category": category,
        "key": canonical_key,
        "reason": "Memory successfully deleted."
    }


if __name__ == "__main__":
    store = InMemoryStore()
    store.put(("tim", "preferences"), "programming_language", {"value": "Python"})
    store.put(("tim", "preferences"), "database_preference", {"value": "PostgreSQL"})
    store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
    store.put(("tim", "profile"), "name", {"value": "Tim"})

    print("\nExperiment 1 - Delete an existing memory")
    result = delete_memory("tim", "preferences", "programming_language", store)
    print(result)
    assert result["status"] == "deleted"
    assert store.get(("tim", "preferences"), "programming_language") is None
    print("PASS: Tim's Python preference was removed.")

    print("\nExperiment 2 - Delete the same memory again")
    result = delete_memory("tim", "preferences", "programming_language", store)
    print(result)
    assert result["status"] == "not_found"
    assert store.get(("tim", "preferences"), "programming_language") is None
    print("PASS: repeated deletion returns not_found.")

    print("\nExperiment 3 - Delete using an alias")
    result = delete_memory("tim", "preferences", "preferred_database", store)
    print(result)
    assert result["status"] == "deleted"
    assert result["key"] == "database_preference"
    assert store.get(("tim", "preferences"), "database_preference") is None
    print("PASS: the alias resolved to database_preference and PostgreSQL was removed.")

    print("\nExperiment 4 - Verify user isolation")
    alex_language = store.get(("alex", "preferences"), "programming_language")
    assert alex_language is not None
    assert alex_language.value == {"value": "Rust"}
    print("PASS: Alex's preference remains:", alex_language.value)

    print("\nExperiment 5 - Verify unrelated memories")
    tim_name = store.get(("tim", "profile"), "name")
    assert tim_name is not None
    assert tim_name.value == {"value": "Tim"}
    print("PASS: Tim's profile remains:", tim_name.value)

    print("\nAll 5 memory deletion experiments passed.")