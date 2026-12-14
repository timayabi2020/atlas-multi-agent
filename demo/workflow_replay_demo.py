from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from database_paths import database_path


SIMULATE_FAILURE = False
DB_PATH = database_path("replay.db")

class AgentState(TypedDict):
    number: int

def increment(state: AgentState):
    print("Incrementing node executing")
    return {"number": state["number"] + 10}

def multiply(state: AgentState):
    print("Multiplying node executing")

    if SIMULATE_FAILURE:
        raise RuntimeError("Simulated failure")
    return {"number": state["number"] * 2}

workflow = StateGraph(AgentState)

workflow.add_node("increment", increment)
workflow.add_node("multiply", multiply)

workflow.add_edge(START, "increment")
workflow.add_edge("increment", "multiply")
workflow.add_edge("multiply", END)

def execute_workflow(thread_id: str, number: int):
    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory)

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        return app.invoke(
            {"number": number},
            config=config
        )
def retrieve_history(thread_id: str):
    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory)

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        return list(app.get_state_history(config))

def retrieve_checkpoint(thread_id: str, checkpoint_id: str):
    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory)

        config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id
            }
        }

        return app.get_state(config)

def replay_workflow(thread_id: str, checkpoint_id: str):
    """Replay the pending nodes from the specified checkpoint in this thread."""
    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory)

        config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id
            }
        }
        snapshot = app.get_state(config)
        if snapshot.created_at is None:
            raise ValueError(
                f"Checkpoint {checkpoint_id!r} was not found in thread {thread_id!r}."
            )

        return app.invoke(
            None,
            config=snapshot.config
        )


if __name__ == "__main__":

    # Executing the complete workflow with 10
    result = execute_workflow("replay-001", 10)

    # Verifying the result is 40
    assert result["number"] == 40

    #Retrieve the checkpoint history
    history = retrieve_history("replay-001")
    print(history)

    # Identify checkpoint before the multiply node
    target_snapshot = next(
        snapshot
        for snapshot in history
        if snapshot.next == ("multiply",)
    )
    checkpoint_id = target_snapshot.config["configurable"]["checkpoint_id"]

    original_checkpoint_id = (
        history[0].config["configurable"]["checkpoint_id"]
    )
    # Replay the workflow from the identified checkpoint
    replay_result = replay_workflow("replay-001", checkpoint_id)
    print(replay_result)

    original_checkpoint = retrieve_checkpoint(
        "replay-001",
        original_checkpoint_id
    )

    assert original_checkpoint.values["number"] == 40
    assert original_checkpoint.next == ()

    # Retrieve specific historical checkpoint
    checkpoint = retrieve_checkpoint("replay-001", checkpoint_id)
    print(checkpoint)

    #Verify its state is 20
    assert checkpoint.values["number"] == 20

    # Verify the replayed result is 40
    assert replay_result["number"] == 40

    updated_history = retrieve_history("replay-001")

    assert len(updated_history) > len(history)

    print("Original checkpoint count:", len(history))
    print("Updated checkpoint count:", len(updated_history))

    print("Workflow replay completed successfully.")