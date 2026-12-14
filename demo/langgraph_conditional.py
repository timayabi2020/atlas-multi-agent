# Build a langgraph application that accepts an integer and performs different operations depending on whether the number is odd or even
# if the number is even, multiply it by 2
# if the number is odd, multiply by 3
# add ten to the result regardless of the path taken
# return the final result

from pathlib import Path
from typing import TypedDict, Literal, NotRequired
from langgraph.graph import StateGraph, START, END

class ConditionalState(TypedDict):
    number: int
    result: NotRequired[int]
    next_action: NotRequired[Literal["multiply_by_2", "multiply_by_3", "add_ten", "finish"]]  

def operation_decider(state: ConditionalState):
    return {
        "next_action": (
            "multiply_by_2" if state['number'] % 2 == 0 else "multiply_by_3"
        )
    }

def multiply_by_2(state: ConditionalState):
    return {
        "result": state['number'] * 2
    }

def multiply_by_3(state: ConditionalState):
    return {
        "result": state['number'] * 3
    }

def add_ten(state: ConditionalState):
    return {
        "result": state['result'] + 10
    }


workflow = StateGraph(ConditionalState)
workflow.add_node("operation_decider", operation_decider)
workflow.add_node("multiply_by_2", multiply_by_2)
workflow.add_node("multiply_by_3", multiply_by_3)
workflow.add_node("add_ten", add_ten)

workflow.add_edge(START, "operation_decider")
workflow.add_conditional_edges(
    "operation_decider",
    lambda state: state['next_action'],
    {
        "multiply_by_2": "multiply_by_2",
        "multiply_by_3": "multiply_by_3"
    }
)

workflow.add_edge("multiply_by_2", "add_ten")
workflow.add_edge("multiply_by_3", "add_ten")
workflow.add_edge("add_ten", END)

app = workflow.compile()
result = app.invoke({
    "number": 5
})
print(result['result'])
with Path(__file__).with_name("graph_conditional.png").open("wb") as f:
    f.write(app.get_graph().draw_mermaid_png())



