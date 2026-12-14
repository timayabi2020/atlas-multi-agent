from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from database_paths import database_path

DB_PATH = database_path("recovery.db")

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

def execute_workflow(thread_id: str, number: int):
    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory, interrupt_before=["multiply"])

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        return app.invoke(
            {"number": number},
            config=config
        )


def resume_workflow(thread_id: str):
    """Open an indepenent connection
    Resume connection without supplying any input"""

    with SqliteSaver.from_conn_string(
        DB_PATH
    ) as memory:
        app = workflow.compile(checkpointer=memory, interrupt_before=["multiply"])

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        return app.invoke(
            None,
            config=config
        )

# with SqliteSaver.from_conn_string(
#     DB_PATH
# ) as memory:
#     app = workflow.compile(checkpointer=memory, interrupt_before=["multiply"])

#     config = {
#         "configurable": {
#             "thread_id": "session-001"
#         }
#     }

#     app.invoke(
#         {"number": 5},
#         config=config
#     )

#     #print(result)

#     snapshot = app.get_state(config)

#     print("Current state:", snapshot.values)
#     print("Next node:", snapshot.next)
#     print("CheckpointID:", snapshot.config["configurable"]["checkpoint_id"])

#     result = app.invoke(
#         None,
#         config=config
#     )
#     print(result)

if __name__ == "__main__":
    # result = execute_workflow("recovery-001", 5)
    # assert result["number"] == 15

    # result = resume_workflow("recovery-001")
    # assert result["number"] == 30


    # result = execute_workflow("recovery-002", 20)

    # assert result["number"] == 30
    # print("Interrupted state:", result)

    result = resume_workflow("recovery-002")

    assert result["number"] == 60
    print("Resumed state:", result)

