from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

#SIMULATE_FAILURE = True
SIMULATE_FAILURE = False
DB_PATH = "failure_recovery.db"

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

with SqliteSaver.from_conn_string(
    DB_PATH
) as memory:
    app = workflow.compile(checkpointer=memory)

    config = {
        "configurable": {
            "thread_id": "session-001"
        }
    }

    try:
        # result = app.invoke(
        #     {"number": 5},
        #     config=config
        # )
        result = app.invoke(
            None,
            config=config
        )
        print(result)
    except RuntimeError as e:
        print("Workflow failed:", e)

    snapshot = app.get_state(config)
    print("Persisted state:", snapshot.values)
    print("Next node:", snapshot.next)
    for task in snapshot.tasks:
        print("Task name:", task.name)
        print("Task ID:", task.id)
        print("Error:", task.error)
