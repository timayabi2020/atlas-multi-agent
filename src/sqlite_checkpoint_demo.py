from typing import TypedDict
import sqlite3
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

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
        "checkpoint.db"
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
        "checkpoint.db"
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
        "checkpoint.db"
    ) as memory:
        app = workflow.compile(checkpointer=memory)
        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }
        return list(app.get_state_history(config))

def inspect_database():
    with sqlite3.connect("checkpoint.db") as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        return tables

# with SqliteSaver.from_conn_string(
#     "checkpoint.db"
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
    for table in inspection:
        print("Table:", table[0])
