import json
from typing import Literal, NotRequired

from langgraph.graph import MessagesState
from langgraph.store.base import BaseStore, SearchItem
from langgraph.store.memory import InMemoryStore
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import HumanMessage
from cross_conversation_memory_demo import format_memories

from memory_extraction_agent import (
    extract_memories,
    ExtractionResult
)

from intelligent_memory_persistence import (
    persist_memory,
    MemoryPersistenceResult
)

from intelligent_memory_deletion import (
    process_memory_deletion,
    DeletionExecutionResult
)

class AgentState(MessagesState):
    memory_extraction: NotRequired[
        ExtractionResult | None
    ]

    memory_persistence: NotRequired[
        list[MemoryPersistenceResult]
    ]

    memory_deletion: NotRequired[
        DeletionExecutionResult | None
    ]


def process_deletion_node(
    state: AgentState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """Process the latest human text and clear stale extraction/persistence state."""
    user_id = config.get("configurable", {}).get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("Configuration must contain a nonblank user_id string.")

    messages = state["messages"]
    if not messages:
        raise ValueError("Memory deletion requires at least one message.")
    latest_message = messages[-1]
    if not isinstance(latest_message, HumanMessage):
        raise TypeError("The latest message must be a HumanMessage for memory deletion.")
    if not isinstance(latest_message.content, str):
        raise TypeError("The latest human message must contain text as a string.")
    if not latest_message.content.strip():
        raise ValueError("The latest human message must not be blank.")

    deletion_result = process_memory_deletion(user_id, latest_message.content, store)
    return {
        "memory_deletion": deletion_result,
        "memory_extraction": None,
        "memory_persistence": [],
    }

def extract_memory_node(
    state: AgentState
) -> dict[str, ExtractionResult]:
    """Extract only after deletion processing confirms no deletion request."""
    deletion_result = state.get("memory_deletion")
    if deletion_result is None or deletion_result["status"] != "no_deletion":
        return {}

    messages = state["messages"]
    if not messages:
        raise ValueError("Memory extraction requires at least one message.")
    latest_message = messages[-1]
    if not isinstance(latest_message, HumanMessage):
        raise TypeError("The latest message must be a HumanMessage for memory extraction.")
    if not isinstance(latest_message.content, str):
        raise TypeError("The latest human message must contain text as a string.")
    if not latest_message.content.strip():
        raise ValueError("The latest human message must not be blank.")

    extraction_result = extract_memories(latest_message.content)
    return {"memory_extraction": extraction_result}

def persist_memory_node(
    state: AgentState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict[str, list[MemoryPersistenceResult]]:
    """Persist completed extraction candidates only on non-deletion turns.

    Store failures propagate; writes are sequential rather than transactional.
    """
    deletion_result = state.get("memory_deletion")
    if deletion_result is None or deletion_result["status"] != "no_deletion":
        return {}
    extraction_result = state.get("memory_extraction")
    if extraction_result is None or extraction_result["status"] != "completed":
        return {}

    user_id = config.get("configurable", {}).get("user_id")
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("Configuration must contain a nonblank user_id string.")

    messages = state["messages"]
    if not messages:
        raise ValueError("Memory persistence requires at least one message.")
    latest_message = messages[-1]
    if not isinstance(latest_message, HumanMessage):
        raise TypeError("The latest message must be a HumanMessage for memory persistence.")
    if not isinstance(latest_message.content, str):
        raise TypeError("The latest human message must contain text as a string.")
    if not latest_message.content.strip():
        raise ValueError("The latest human message must not be blank.")

    results = [
        persist_memory(user_id, candidate, latest_message.content, store)
        for candidate in extraction_result["memories"]
    ]
    return {"memory_persistence": results}

def format_user_memories(
    user_id: str,
    store: BaseStore
) -> str:
    """Return all of one user's namespaces, keys, and stored values as JSON data."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a nonblank string.")

    memories: list[SearchItem] = []
    offset = 0
    page_size = 100
    while True:
        page = store.search((user_id,), limit=page_size, offset=offset)
        memories.extend(page)
        if len(page) < page_size:
            return format_memories(memories)
        offset += len(page)

def format_memory_operations(
        state: AgentState
) -> str:
    """Serialize operation outcomes without treating extraction candidates as saved facts."""
    deletion = state.get("memory_deletion")
    persistence = state.get("memory_persistence", [])
    extraction = state.get("memory_extraction")
    extraction_summary = None
    if extraction is not None:
        extraction_summary = {
            "status": extraction["status"],
            "candidate_count": len(extraction["memories"]),
        }
        if "error" in extraction:
            extraction_summary["error"] = extraction["error"]

    return json.dumps(
        {
            "deletion": deletion,
            "persistence": persistence,
            "extraction": extraction_summary,
        },
        indent=2,
    )

def run_deletion_node_experiments() -> None:
    """Run five independent live-model cases, checking stored data and state resets."""
    experiments = [
        ("What is Docker?", "no_deletion", True),
        ("Forget my preferred programming language.", "deleted", False),
        ("Forget that.", "clarification_required", True),
        ("Forget everything about me.", "unsupported", True),
        ("Do not forget my preferred programming language.", "no_deletion", True),
    ]
    namespace = ("tim", "preferences")
    key = "programming_language"
    print("Each experiment starts with a fresh store containing Tim's Python preference.")
    for number, (message, expected_status, retained) in enumerate(experiments, start=1):
        store = InMemoryStore()
        stored_value = {"value": "Python"}
        store.put(namespace, key, stored_value)
        state: AgentState = {
            "messages": [HumanMessage(content=message)],
            "memory_extraction": {
                "status": "completed",
                "memories": [{
                    "category": "preferences", "key": key, "value": "Python",
                    "evidence": "I prefer Python.", "reason": "Previous turn.",
                }],
            },
            "memory_persistence": [{
                "category": "preferences", "key": key,
                "operation": "CREATE", "reason": "Previous turn.",
            }],
        }
        update = process_deletion_node(
            state, {"configurable": {"user_id": "tim"}}, store=store
        )
        result = update["memory_deletion"]
        actual = {
            (memory.namespace, memory.key): memory.value
            for memory in store.search((), limit=100)
        }
        expected = {(namespace, key): stored_value} if retained else {}
        print(f"\nExperiment {number}: {message}")
        print("Expected / actual status:", expected_status, "/", result["status"])
        print("Reason:", result["reason"])
        print("Expected Python:", "retained" if retained else "removed")
        assert result["status"] == expected_status, (
            f"Experiment {number}: expected {expected_status}, got {result['status']}"
        )
        assert result["deleted_count"] == (0 if retained else 1), (
            f"Experiment {number}: incorrect deletion count."
        )
        assert actual == expected, (
            f"Experiment {number}: expected store {expected}, got {actual}"
        )
        assert update["memory_extraction"] is None, "Extraction result was not reset."
        assert update["memory_persistence"] == [], "Persistence results were not reset."
        assert "messages" not in update, "Deletion must not modify conversation history."
        print("PASS: store contents and state resets verified.")
    print("\nAll 5 deletion node experiments passed.")


def run_extraction_node_experiments() -> None:
    """Supply deletion outcomes and test extraction without persistence or store changes."""
    experiments: list[
        tuple[
            str,
            Literal["no_deletion", "deleted", "clarification_required", "unsupported", "failed"] | None,
            list[tuple[str, str, str]] | None,
        ]
    ] = [
        ("I prefer Python.", "no_deletion", [("preferences", "programming_language", "Python")]),
        ("What is Docker?", "no_deletion", []),
        (
            "My name is Tim. I prefer Python and I am building Atlas.", "no_deletion",
            [
                ("profile", "name", "Tim"),
                ("preferences", "programming_language", "Python"),
                ("projects", "current_project", "Atlas"),
            ],
        ),
        ("Forget that I prefer Python.", "deleted", None),
        ("Forget that.", "clarification_required", None),
        ("Forget everything about me.", "unsupported", None),
        ("I prefer Python.", "failed", None),
        ("I prefer Python.", None, None),
    ]
    print("Deletion outcomes are supplied fixtures; only the first three cases call the live extractor.")
    for number, (message, status, expected) in enumerate(experiments, start=1):
        state: AgentState = {
            "messages": [HumanMessage(content=message)],
            "memory_extraction": None,
            "memory_persistence": [],
        }
        if status is not None:
            state["memory_deletion"] = {
                "status": status,
                "intent": (
                    "no_deletion" if status == "no_deletion"
                    else "delete_single" if status == "deleted"
                    else "delete_all" if status == "unsupported"
                    else "ambiguous"
                ),
                "category": "preferences" if status == "deleted" else None,
                "key": "programming_language" if status == "deleted" else None,
                "deleted_count": 1 if status == "deleted" else 0,
                "reason": "Supplied deletion outcome for extraction-node testing.",
            }
        update = extract_memory_node(state)
        print(f"\nExperiment {number}: {message}")
        print("Deletion status:", status or "Missing deletion result")
        print("Expected extraction:", None if expected is None else len(expected))
        if expected is None:
            assert update == {}, f"Experiment {number}: extraction should be skipped."
            assert state["memory_extraction"] is None
            print("Actual extraction: None (skipped)")
        else:
            result = update["memory_extraction"]
            print("Actual extraction:", result)
            assert result["status"] == "completed", (
                f"Experiment {number}: extraction failed: {result.get('error', 'unknown error')}"
            )
            memories = result["memories"]
            actual = [(item["category"], item["key"], item["value"]) for item in memories]
            assert len(actual) == len(expected) and set(actual) == set(expected), (
                f"Experiment {number}: expected {expected}, got {actual}"
            )
            assert all(item["evidence"].strip() and item["evidence"] in message for item in memories), (
                f"Experiment {number}: evidence must be verbatim user text."
            )
            assert set(update) == {"memory_extraction"}, "Expected only an extraction update."
        assert state["memory_extraction"] is None, "Input extraction state was mutated."
        assert state["memory_persistence"] == [], "Input persistence state was mutated."
        print("PASS")
    print("\nAll 8 extraction node experiments passed.")


def run_persistence_node_experiments() -> None:
    """Run six sequential persistence cases and seven independent defensive cases."""
    config: RunnableConfig = {"configurable": {"user_id": "tim"}}
    deletion: DeletionExecutionResult = {
        "status": "no_deletion", "intent": "no_deletion",
        "category": None, "key": None, "deleted_count": 0,
        "reason": "Supplied non-deletion outcome.",
    }
    namespace = ("tim", "preferences")
    key = "programming_language"
    store = InMemoryStore()
    store.put(("alex", "preferences"), key, {"value": "Go"})
    expected_store = {(("alex", "preferences"), key): {"value": "Go"}}
    sequential = [
        ("I prefer Python.", "Python", "CREATE", "Python"),
        ("Python is my preferred language.", "Python", "NO_OP", "Python"),
        ("I might switch to Java.", "Java", "CONFLICT", "Python"),
        ("I now prefer Java.", "Java", "UPDATE", "Java"),
        ("My colleague prefers Rust.", "Rust", "CONFLICT", "Java"),
        ("Actually, I now prefer Rust.", "Rust", "UPDATE", "Rust"),
    ]
    print("Deletion/extraction results are fixtures; conflicts use the live classifier.")
    print("\nPart A: six sequential cases using the same store.")
    for number, (message, value, operation, stored_language) in enumerate(sequential, start=1):
        state: AgentState = {
            "messages": [HumanMessage(content=message)],
            "memory_deletion": deletion,
            "memory_extraction": {
                "status": "completed",
                "memories": [{
                    "category": "preferences", "key": key, "value": value,
                    "evidence": message, "reason": "Supplied persistence candidate.",
                }],
            },
        }
        update = persist_memory_node(state, config, store=store)
        results = update["memory_persistence"]
        if operation in ("CREATE", "UPDATE"):
            expected_store[(namespace, key)] = {
                "value": value, "evidence": message,
                "reason": "Supplied persistence candidate.", "source": "automatic_extraction",
            }
        actual = {
            (memory.namespace, memory.key): memory.value
            for memory in store.search((), limit=100)
        }
        stored = store.get(namespace, key)
        print(f"\nExperiment {number}: {message}")
        print("Expected operation:", operation)
        print("Actual results:", results)
        print("Expected / actual language:", stored_language, "/", None if stored is None else stored.value["value"])
        assert len(results) == 1 and results[0]["operation"] == operation, (
            f"Experiment {number}: expected one {operation} result, got {results}"
        )
        assert results[0]["category"] == "preferences" and results[0]["key"] == key
        assert stored is not None and stored.value["value"] == stored_language
        assert actual == expected_store, (
            f"Experiment {number}: exact stored records or metadata differ."
        )
        print("PASS: exact store contents verified, including Alex's unchanged memory.")

    message = "My name is Tim. I prefer Python and I am building Atlas."
    extraction: ExtractionResult = {
        "status": "completed",
        "memories": [
            {
                "category": "profile", "key": "name", "value": "Tim",
                "evidence": "My name is Tim.", "reason": "Supplied name candidate.",
            },
            {
                "category": "preferences", "key": key, "value": "Python",
                "evidence": "I prefer Python", "reason": "Supplied language candidate.",
            },
            {
                "category": "projects", "key": "current_project", "value": "Atlas",
                "evidence": "I am building Atlas", "reason": "Supplied project candidate.",
            },
        ],
    }
    scenarios = [
        "Three new extracted memories",
        "Empty extracted memories",
        "Failed extraction",
        "Missing extraction result",
        "Successful deletion with stale extraction",
        "Failed deletion with valid extraction",
        "Missing deletion result",
    ]
    print("\nPart B: a fresh store for every defensive case.")
    for number, scenario in enumerate(scenarios, start=7):
        store = InMemoryStore()
        state = {
            "messages": [HumanMessage(content=message)],
            "memory_deletion": deletion,
            "memory_extraction": extraction,
        }
        if number == 8:
            state["memory_extraction"] = {"status": "completed", "memories": []}
        elif number == 9:
            state["memory_extraction"] = {
                "status": "failed", "memories": [], "error": "Supplied extraction failure.",
            }
        elif number == 10:
            del state["memory_extraction"]
        elif number == 11:
            state["memory_deletion"] = {
                **deletion, "status": "deleted", "intent": "delete_single",
                "category": "preferences", "key": key, "deleted_count": 1,
            }
        elif number == 12:
            state["memory_deletion"] = {**deletion, "status": "failed", "intent": "ambiguous"}
        elif number == 13:
            del state["memory_deletion"]
        update = persist_memory_node(state, config, store=store)
        results = update.get("memory_persistence", [])
        actual = {
            (memory.namespace, memory.key): memory.value
            for memory in store.search((), limit=100)
        }
        print(f"\nExperiment {number}: {scenario}")
        print("Actual results:", results)
        if number == 7:
            assert len(results) == 3 and all(item["operation"] == "CREATE" for item in results)
            assert {(item["category"], item["key"]) for item in results} == {
                (item["category"], item["key"]) for item in extraction["memories"]
            }
            expected = {
                (("tim", item["category"]), item["key"]): {
                    field: value for field, value in item.items() if field not in ("category", "key")
                } | {"source": "automatic_extraction"}
                for item in extraction["memories"]
            }
            assert actual == expected, "Three CREATE results must match three actual stored records."
        else:
            assert update == ({"memory_persistence": []} if number == 8 else {}), (
                f"Experiment {number}: expected empty results, got {update}"
            )
            assert actual == {}, f"Experiment {number}: defensive case unexpectedly wrote memories."
        print("PASS: results and actual store contents verified.")
    print("\nAll 13 persistence node experiments passed.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run live intelligent-memory node experiments.")
    demos = parser.add_mutually_exclusive_group()
    demos.add_argument(
        "--extraction-demo", action="store_true",
        help="Run the eight extraction cases instead of the five deletion cases.",
    )
    demos.add_argument(
        "--persistence-demo", action="store_true",
        help="Run the thirteen persistence cases instead of the five deletion cases.",
    )
    args = parser.parse_args()
    if args.persistence_demo:
        run_persistence_node_experiments()
    elif args.extraction_demo:
        run_extraction_node_experiments()
    else:
        run_deletion_node_experiments()