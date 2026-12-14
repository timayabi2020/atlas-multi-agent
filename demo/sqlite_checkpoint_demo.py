from typing import TypedDict
import sqlite3
from contextlib import closing
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from database_paths import database_path

DB_PATH = database_path("checkpoint.db")

class AgentState(TypedDict):
    number: int

def increment(state: AgentState):
    print("Incrementing node executing")
    return {"number": state["number"] + 10}

def multiply(state: AgentState):
    print("Multiplying node executing")
    return {"number": state["number"] * 2}

workflow = StateGraph(AgentState)

workflow.add_node("increment", increment)
workflow.add_node("multiply", multiply)

workflow.add_edge(START, "increment")
workflow.add_edge("increment", "multiply")
workflow.add_edge("multiply", END)

def execute_workflow(thread_id:str, number:int):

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

def retrieve_state(thread_id: str):
    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory)
        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }
        return app.get_state(config)

def retrieve_history(thread_id: str):
    """Load checkpoint history before closing the database connection."""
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

def inspect_database():
    # with sqlite3.connect(DB_PATH) as conn:
    #     cursor = conn.cursor()
    #     cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    #     tables = cursor.fetchall()
    #     return tables

    """This function should retrieve and display
    1. Total number of unique threads
    2. Total number of checkpoints
    4. Number of checkpoints per thread
    5. Checkpoint IDs and their parent IDs"""

    with closing(sqlite3.connect(DB_PATH)) as conn:
        cursor = conn.cursor()

        # Total number of unique threads
        cursor.execute("SELECT COUNT(DISTINCT thread_id) FROM checkpoints;")
        total_threads = cursor.fetchone()[0]

        # Total number of checkpoints
        cursor.execute("SELECT COUNT(*) FROM checkpoints;")
        total_checkpoints = cursor.fetchone()[0]

        # Number of checkpoints per thread
        cursor.execute("SELECT thread_id, COUNT(*) FROM checkpoints GROUP BY thread_id;")
        checkpoints_per_thread = cursor.fetchall()

        # Checkpoint IDs and their parent IDs
        cursor.execute("SELECT checkpoint_id, parent_checkpoint_id FROM checkpoints;")
        checkpoint_ids = cursor.fetchall()

        return {
            "total_threads": total_threads,
            "total_checkpoints": total_checkpoints,
            "checkpoints_per_thread": checkpoints_per_thread,
            "checkpoint_ids": checkpoint_ids
        }

# with SqliteSaver.from_conn_string(
#     DB_PATH
# ) as memory:
#     app = workflow.compile(checkpointer=memory)

    # config_a = {
    #     "configurable": {
    #         "thread_id": "session-001"
    #     }
    
    # }

    # config_b = {
    #     "configurable": {
    #         "thread_id": "session-002"
    #     }
    # }

    # config_c = {
    #     "configurable": {
    #         "thread_id": "session-003"
    #     }
    # }

    # result_a = app.invoke(
    #     {"number": 5},
    #     config=config_a
    # )

    # result_b = app.invoke(
    #     {"number": 20},
    #     config=config_b
    # )

    # result_c = app.invoke(
    #     {"number": 100},
    #     config=config_c
    # )

    # assert app.get_state(config_a).values["number"] == 30
    # assert app.get_state(config_b).values["number"] == 60
    # assert app.get_state(config_c).values["number"] == 220

    # print(result)

    # snapshot_a = app.get_state(config_a)

    # print("Recovered state:", snapshot_a.values)
    # print("Next node:", snapshot_a.next)
    # print("Created at: ", snapshot_a.created_at)

    # Rettrieving without invoking again

    # for label, config in [("a", config_a), ("b", config_b), ("c", config_c)]:
    #     print(f"\nThread {label} history ")
    #     for snapshot in app.get_state_history(config):
    #         print("Checkpoint ID:",
    #             snapshot.config["configurable"]["checkpoint_id"])
    #         print("State:", snapshot.values)
    #         print("Next node:", snapshot.next)
    #         print("Created at:", snapshot.created_at)
    #         print("Step:", snapshot.metadata.get("step"))
    #         print("Source:", snapshot.metadata.get("source"))
    #         print("-" * 50)

if __name__ == "__main__":
    execute_workflow("session-004", 50)
    result = retrieve_state("session-004")

    assert result.values["number"] == 120
    print(result)

    history = retrieve_history("session-004")
    for snapshot in history:
        print("Checkpoint ID:", snapshot.config["configurable"]["checkpoint_id"])
        print("State:", snapshot.values)
        print("Next node:", snapshot.next)
        print("Created at:", snapshot.created_at)
        print("Step:", snapshot.metadata.get("step"))
        print("-" * 50)

    inspection = inspect_database()
    print("Database inspection:")
    print("Total threads:", inspection["total_threads"])
    print("Total checkpoints:", inspection["total_checkpoints"])
    print("Checkpoints per thread:")
    for thread_id, count in inspection["checkpoints_per_thread"]:
        print(f"  Thread {thread_id}: {count}")
    print("Checkpoint IDs and their parent IDs:")
    for checkpoint_id, parent_id in inspection["checkpoint_ids"]:
        print(f"  Checkpoint ID: {checkpoint_id}, Parent ID: {parent_id}")

    sql_counts = dict(inspection["checkpoints_per_thread"])
    sql_count = sql_counts["session-004"]
    langgraph_count = len(history)

    assert sql_count == langgraph_count, \
    "Checkpoint counts do not match"

    print("SQLite checkpoint count:", sql_count)
    print("LangGraph checkpoint count:", langgraph_count)
    print("Checkpoint validation passed.")
