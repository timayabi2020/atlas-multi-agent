from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

class AgentState(TypedDict):
    number: int

def increment(state: AgentState):
    return {"number": state["number"] + 10}

def multiply(state: AgentState):
    return {"number": state["number"] * 2}


workflow = StateGraph(AgentState)

workflow.add_node("increment", increment)
workflow.add_node("multiply", multiply)

workflow.add_edge(START, "increment")
workflow.add_edge("increment", "multiply")
workflow.add_edge("multiply", END)

memory = InMemorySaver()
app = workflow.compile(checkpointer=memory)


config_a = {
    "configurable": {
        "thread_id": "session-001"
    }
}

config_b = {
    "configurable": {
        "thread_id": "session-002"
    }
}

result_a = app.invoke({"number": 5}, config=config_a)
result_b = app.invoke({"number": 20}, config=config_b)

print("Threa A: ",result_a)
print("Threa B: ",result_b)

# Retrieving each result's saved state

assert app.get_state(config_a).values == {"number": 30}
assert app.get_state(config_b).values == {"number": 60}


app.invoke({"number": 100}, config=config_a)

print("\nBefore state modification")
print("Thread A:", app.get_state(config_a).values)

previous_snapshot = app.get_state(config_a)
previous_config = previous_snapshot.config

app.update_state(
    config_a,
    {"number": 50}
)

print("\nAfter state modification:")
print(app.get_state(config_a).values)

print("Thread B:", app.get_state(config_b).values)

assert app.get_state(config_a).values == {"number": 50}
assert app.get_state(config_b).values == {"number": 60}

# Retrieving complete checkpoint history

# for snapshot in app.get_state_history(config):
#     print("State", snapshot.values)
#     print("Next node", snapshot.next)
#     print("Config", snapshot.config)
#     print("-" * 50)

for label, config in (("A", config_a), ("B", config_b)):
    print(f"\nThread {label} history:")
    for snapshot in app.get_state_history(config):
        print("Checkpoint ID:",
              snapshot.config["configurable"]["checkpoint_id"])
        print("State:", snapshot.values)
        print("Next node:", snapshot.next)
        print("Created at:", snapshot.created_at)
        print("Step:", snapshot.metadata.get("step"))
        print("Source:", snapshot.metadata.get("source"))
        print("-" * 50)