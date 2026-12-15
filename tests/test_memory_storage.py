
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_storage import (
    open_memory_store,
    open_checkpointer
)


from langgraph.graph import StateGraph, START, END
from typing import TypedDict


class TestState(TypedDict):
    number: int


def increment(state: TestState):

    return {
        "number": state["number"] + 1
    }


def build_test_graph(checkpointer):

    graph = StateGraph(TestState)

    graph.add_node("increment", increment)
    graph.add_edge(START, "increment")
    graph.add_edge("increment", END)

    return graph.compile(
        checkpointer=checkpointer
    )


def run_tests():

    with TemporaryDirectory() as directory:

        with patch(
            "memory_storage.DATA_DIR",
            Path(directory)
        ):

            # Experiment 1: Create persistent memory

            with open_memory_store() as store:

                store.put(
                    ("tim", "preferences"),
                    "programming_language",
                    {"value": "Python"}
                )

                item = store.get(
                    ("tim", "preferences"),
                    "programming_language"
                )

                assert item.value["value"] == "Python"

            print("Experiment 1: Memory creation PASSED")

            # Experiment 2: Reopen database

            with open_memory_store() as store:

                item = store.get(
                    ("tim", "preferences"),
                    "programming_language"
                )

                assert item.value["value"] == "Python"

            print("Experiment 2: Durable persistence PASSED")

            # Experiment 3: User isolation

            with open_memory_store() as store:

                store.put(
                    ("alex", "preferences"),
                    "programming_language",
                    {"value": "Rust"}
                )

                tim = store.search(("tim",))
                alex = store.search(("alex",))

                assert len(tim) == 1
                assert len(alex) == 1

                assert tim[0].value["value"] == "Python"
                assert alex[0].value["value"] == "Rust"

            print("Experiment 3: User isolation PASSED")

            # Experiment 4: Persistent deletion

            with open_memory_store() as store:

                store.delete(
                    ("tim", "preferences"),
                    "programming_language"
                )

            with open_memory_store() as store:

                assert store.get(
                    ("tim", "preferences"),
                    "programming_language"
                ) is None

                assert store.get(
                    ("alex", "preferences"),
                    "programming_language"
                ).value["value"] == "Rust"

            print("Experiment 4: Persistent deletion PASSED")

            # Experiment 5: Checkpoint creation

            config = {
                "configurable": {
                    "thread_id": "tim:session-001"
                }
            }

            with open_checkpointer() as checkpointer:

                app = build_test_graph(checkpointer)

                result = app.invoke(
                    {"number": 10},
                    config=config
                )

                assert result["number"] == 11

            print("Experiment 5: Checkpoint creation PASSED")

            # Experiment 6: Checkpoint recovery

            with open_checkpointer() as checkpointer:

                app = build_test_graph(checkpointer)

                snapshot = app.get_state(config)

                assert snapshot.values["number"] == 11

            print("Experiment 6: Checkpoint recovery PASSED")

    print("\nAll 6 storage experiments passed.")


if __name__ == "__main__":
    run_tests()
