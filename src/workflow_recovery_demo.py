from typing import TypedDict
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

with SqliteSaver.from_conn_string(
    "recovery.db"
) as memory:
    app = workflow.compile(checkpointer=memory, interrupt_before=["multiply"])

    config = {
        "configurable": {
            "thread_id": "session-001"
        }
    }

    app.invoke(
        {"number": 5},
        config=config
    )

    #print(result)

    snapshot = app.get_state(config)

    print("Current state:", snapshot.values)
    print("Next node:", snapshot.next)
    print("CheckpointID:", snapshot.config["configurable"]["checkpoint_id"])

    result = app.invoke(
        None,
        config=config
    )
    print(result)