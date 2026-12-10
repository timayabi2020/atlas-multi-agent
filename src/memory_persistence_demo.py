from langgraph.store.memory import InMemoryStore
from langgraph.store.base import BaseStore

from memory_extraction_agent import (
    ExtractionResult,
    extract_memories
)

def persist_memories(
        user_id: str,
        extraction_result: ExtractionResult,
        store: BaseStore
) -> None:
    if extraction_result["status"] != "completed":
        print(f"Cannot persist memories, extraction failed: {extraction_result.get('error')}")
        return

    for candidate in extraction_result["memories"]:
        category = candidate["category"]
        key = candidate["key"]
        value = candidate["value"]

        namespace = (user_id, category)
        # Check whether memory already exists
        existing = store.get(namespace, key)
        if existing is None:
            store.put(
                namespace,
                key,
                {
                    "value": value,
                    "evidence": candidate["evidence"],
                    "reason": candidate["reason"],
                    "source": "automatic_extraction"
                }
            )
            print(f"Memory persisted: {key}")
        elif existing.value["value"] == value:
            print(f"Duplicate memory skipped: {key}")

        else:
            print(f"Conflicting memory skipped: {key}")

if __name__ == "__main__":

    store = InMemoryStore()

    while True:

        user_id = input("\nEnter user ID: ").strip()

        if user_id.lower() == "exit":
            break

        user_message = input("Enter your message: ")

        extraction_result = extract_memories(user_message)

        persist_memories(
            user_id,
            extraction_result,
            store
        )

        print("\nStored memories:")

        for memory in store.search((user_id,)):
            print(memory.namespace)
            print(memory.key)
            print(memory.value)
            print("--" * 40)