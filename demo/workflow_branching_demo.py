from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from database_paths import database_path


SIMULATE_FAILURE = False
DB_PATH = database_path("branching.db")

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


def execute_workflow(thread_id: str, number:int):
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

def fork_workflow(
        thread_id: str,
        checkpoint_id: str,
        new_number: int
):
    """Create a modified historical checkpoint and return its configuration."""
    with SqliteSaver.from_conn_string(DB_PATH) as memory:
        app = workflow.compile(checkpointer=memory)
        config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint_id
            }
        }
        checkpoint = app.get_state(config)
        if checkpoint.created_at is None:
            raise ValueError(
                f"Checkpoint {checkpoint_id!r} was not found in thread {thread_id!r}."
            )

        return app.update_state(
            checkpoint.config,
            {"number": new_number},
            as_node="increment"
        )

if __name__ == "__main__":

    # Execute the original workflow with input 10
    thread_id = "branch-001"
    number = 10
    result = execute_workflow(thread_id, number)
    print("Original workflow result:", result)

    # Verifying the original result as 40
    assert result["number"] == 40

    history = retrieve_history(thread_id)
    original_completed = history[0]
    original_completed_id = original_completed.config["configurable"]["checkpoint_id"]
    target_snapshot = next(
        snapshot
        for snapshot in history
        if snapshot.next == ("multiply",)
    )
    checkpoint_id = target_snapshot.config["configurable"]["checkpoint_id"]
    print("Original intermediate checkpoint ID:", checkpoint_id)

    # Fork the workflow with a new number
    new_number = 100
    new_config = fork_workflow(thread_id, checkpoint_id, new_number)
    print("Forked workflow new configuration:", new_config)

    # Verify checkpoint id differs from the historical one
    new_checkpoint_id = new_config["configurable"]["checkpoint_id"]
    print("New checkpoint ID:", new_checkpoint_id)
    assert new_checkpoint_id != checkpoint_id

    # Verify the new checkpoint has multiply as its next node
    forked_checkpoint = retrieve_checkpoint(thread_id, new_checkpoint_id)
    assert forked_checkpoint.next == ("multiply",)
    assert forked_checkpoint.values["number"] == new_number

    # Execute the new branch
    new_result = replay_workflow(thread_id, new_checkpoint_id)
    print("New branch workflow result:", new_result)
    assert new_result["number"] == 200

    # Retrieve the original completed checkpoint and verify its value is still 40
    original_checkpoint = retrieve_checkpoint(thread_id, original_completed_id)
    print("Original completed checkpoint state:", original_checkpoint.values)
    assert original_checkpoint.values["number"] == 40

    # Verify the original intermediate checkpoint still contains 20
    intermediate_checkpoint = retrieve_checkpoint(thread_id, checkpoint_id)
    print("Original intermediate checkpoint state:", intermediate_checkpoint.values)
    assert intermediate_checkpoint.values["number"] == 20

    # Confirm additional checkpoints have been created
    new_history = retrieve_history(thread_id)
    print("Workflow history:", new_history)
    assert len(new_history) > len(history)

