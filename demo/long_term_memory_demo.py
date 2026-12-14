import argparse
from typing import Any

from langgraph.store.base import Item, SearchItem
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()

def save_memory(
        user_id: str,
        category: str,
        key: str,
        value: dict[str, Any]
) -> None:
    """Save a record within one user's category; keys may repeat across users."""
    store.put(
        (user_id, category),
        key,
        value
    )

def get_memory(
        user_id: str,
        category: str,
        key: str
) -> Item | None:
    """Return a user's record, or None if that user has no matching record."""
    return store.get(
        (user_id, category),
        key
    )

def search_memories(
        user_id: str,
        category: str,
        query: dict[str, Any] | None = None
) -> list[SearchItem]:
    """Search one user's category using an optional value-field filter."""
    return store.search(
        (user_id, category),
        filter=query,
    )

def delete_memory(
        user_id: str,
        category: str,
        key: str
) -> None:
    store.delete(
        (user_id, category),
        key
    )

def list_memory_namespaces(
        user_id: str
) -> list[tuple[str, ...]]:
    return store.list_namespaces(
        prefix=(user_id,),
    )


def run_isolation_demo() -> None:
    """Demonstrate user-scoped memory with assertions and no model calls."""
    profiles = {
        "tim": {
            "name": "Tim",
            "profession": "Software engineer",
            "programming_language": "Python",
            "database": "SQLite",
            "project": "Atlas",
        },
        "alex": {
            "name": "Alex",
            "profession": "Doctor",
            "programming_language": "JavaScript",
            "database": "MySQL",
            "project": "Sprout",
        },
    }
    for key in profiles["tim"]:
        for user_id, profile in profiles.items():
            save_memory(user_id, "profile", key, {"value": profile[key]})

    for user_id, profile in profiles.items():
        print(f"\n{profile['name']}'s memories:")
        for key, value in profile.items():
            item = get_memory(user_id, "profile", key)
            assert item is not None, f"Missing {user_id}'s {key}"
            assert item.namespace == (user_id, "profile")
            assert item.key == key
            assert item.value == {"value": value}
            print(f"  {key}: {item.value['value']}")
    print("\nPASS: identical keys retain separate records for each user.")

    for user_id, other_user in (("tim", "alex"), ("alex", "tim")):
        results = search_memories(user_id, "profile")
        assert {item.key: item.value for item in results} == {
            key: {"value": value} for key, value in profiles[user_id].items()
        }
        assert all(item.namespace == (user_id, "profile") for item in results)
        assert search_memories(
            user_id, "profile", {"value": profiles[other_user]["name"]}
        ) == []
        own_name = search_memories(user_id, "profile", {"value": profiles[user_id]["name"]})
        assert [item.key for item in own_name] == ["name"]
    assert search_memories("unknown-user", "profile") == []
    print("PASS: searches and filters do not leak the other user's records.")

    tim_before = get_memory("tim", "profile", "database")
    alex_before = get_memory("alex", "profile", "database")
    assert tim_before is not None and alex_before is not None
    print("\nTim's database before update:", tim_before.value)
    print("  created_at:", tim_before.created_at.isoformat())
    print("  updated_at:", tim_before.updated_at.isoformat())

    save_memory("tim", "profile", "database", {"value": "PostgreSQL"})
    tim_after = get_memory("tim", "profile", "database")
    alex_after = get_memory("alex", "profile", "database")
    assert tim_after is not None and alex_after is not None
    assert tim_after.value == {"value": "PostgreSQL"}
    assert tim_after.created_at >= tim_before.created_at
    assert tim_after.updated_at >= tim_before.updated_at
    assert alex_after.value == alex_before.value == {"value": "MySQL"}
    assert alex_after.created_at == alex_before.created_at
    assert alex_after.updated_at == alex_before.updated_at
    print("Tim's database after update:", tim_after.value)
    print("  created_at:", tim_after.created_at.isoformat())
    print("  updated_at:", tim_after.updated_at.isoformat())
    print("This InMemoryStore replaces the record; created_at may change on update.")
    print("PASS: updating Tim's database leaves Alex's value and timestamps unchanged.")

    delete_memory("tim", "profile", "database")
    assert get_memory("tim", "profile", "database") is None
    alex_after_delete = get_memory("alex", "profile", "database")
    assert alex_after_delete is not None
    assert alex_after_delete.value == alex_before.value == {"value": "MySQL"}
    assert alex_after_delete.created_at == alex_before.created_at
    assert alex_after_delete.updated_at == alex_before.updated_at
    assert len(search_memories("tim", "profile")) == 4
    assert len(search_memories("alex", "profile")) == 5
    print("Alex's database after Tim's update and deletion:", alex_after_delete.value)
    print("  created_at:", alex_after_delete.created_at.isoformat())
    print("  updated_at:", alex_after_delete.updated_at.isoformat())
    print("PASS: deleting Tim's database leaves Alex's value and timestamps unchanged.")

    for user_id in ("tim", "alex", "tim-other"):
        save_memory(user_id, "preferences", "language", {"value": "English"})
    for user_id in ("tim", "alex"):
        assert set(list_memory_namespaces(user_id)) == {
            (user_id, "profile"),
            (user_id, "preferences"),
        }
    assert list_memory_namespaces("unknown-user") == []
    print("PASS: namespace listing is scoped to the exact user.")
    assert get_memory("unknown-user", "profile", "name") is None
    assert get_memory("tim", "profile", "unknown-key") is None
    assert get_memory("tim", "other-category", "name") is None
    print("\nAll memory isolation assertions passed.")


def run_scope_demo() -> None:
    """Show that identical namespaces and keys do not share data across store instances."""
    store_a = InMemoryStore()
    store_b = InMemoryStore()
    namespace = ("tim", "profile")
    key = "name"
    store_a.put(namespace, key, {"value": "Tim"})

    saved = store_a.get(namespace, key)
    missing = store_b.get(namespace, key)
    assert saved is not None
    assert saved.value == {"value": "Tim"}
    assert missing is None
    print("store_a:", saved.value)
    print("store_b:", missing)
    print("The namespace and key are identical, but each store instance owns separate data.")
    print("InMemoryStore keeps data in RAM, not durable storage.")
    print("After this process exits, run with --check-restart without recreating the memories.")


def check_memory_after_restart() -> None:
    """Check a newly created store without saving or recreating any memories."""
    memory = get_memory("tim", "profile", "name")
    assert memory is None, "A fresh process should not contain the previous in-memory record."
    print("After restart:", memory)
    print("The previous process's memory was not persisted; the new store starts empty.")
    print("User namespaces control memory scope. A persistent backend provides storage durability.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demonstrate memory isolation and store lifetime.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scope-demo", action="store_true", help="Compare two independent stores.")
    mode.add_argument(
        "--check-restart",
        action="store_true",
        help="Check an empty store after restarting, without recreating memories.",
    )
    args = parser.parse_args()
    if args.scope_demo:
        run_scope_demo()
    elif args.check_restart:
        check_memory_after_restart()
    else:
        run_isolation_demo()