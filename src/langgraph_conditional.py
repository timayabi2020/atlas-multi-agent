# Build a langgraph application that accepts an integer and performs different operations depending on whether the number is odd or even
# if the number is even, multiply it by 2
# if the number is odd, multiply by 3
# add ten to the result regardless of the path taken
# return the final result

from typing import TypedDict, Literal, NotRequired
from langgraph.graph import StateGraph, START, END

class ConditionalState(TypedDict):
    number: int
    result: NotRequired[int]
    next_action: NotRequired[Literal["multiply_by_2", "multiply_by_3", "add_ten", "finish"]]  

def operation_decider(state: ConditionalState):
    if state['number'] % 2 == 0:
        state['next_action'] = "multiply_by_2"
    else:
        state['next_action'] = "multiply_by_3"
    return state

def multiply_by_2(state: ConditionalState):
    state['result'] = state['number'] * 2
    return state

def multiply_by_3(state: ConditionalState):
    state['result'] = state['number'] * 3
    return state

def add_ten(state: ConditionalState):
    state['result'] += 10
    return state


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
with open("graph_conditional.png", "wb") as f:
    f.write(app.get_graph().draw_mermaid_png())



