# Build a LangGraph application that accepts a number, doubles it, adds 10 and calculates its square

from pathlib import Path
from typing import TypedDict, Literal, NotRequired
from langgraph.graph import StateGraph, START, END

class MathState(TypedDict):
    number: int
    doubled: NotRequired[int]
    added_ten: NotRequired[int]
    squared: NotRequired[int]
    next_action: NotRequired[Literal["double_number", "add_ten", "square", "finish"]]


# def supervisor(state: MathState):
#     if 'doubled' not in state:
#         return {"next_action":"double_number"}
#     if 'added_ten' not in state:
#         return {"next_action":"add_ten"}

#     if 'squared' not in state:
#         return {"next_action":"square"}
#     return {"next_action":"finish"}

def double_number(state: MathState):
    state['doubled'] =state['number'] * 2
    return state


def add_ten(state: MathState):
    state['added_ten'] = state['doubled'] + 10
    return state

def square(state: MathState):
    state['squared'] = state['added_ten'] ** 2
    return state

# def route(state: MathState) -> Literal[
#     "double_number",
#     "add_ten",
#     "square",
#     "finish"]:
#     return state['next_action']

workflow = StateGraph(MathState)
# workflow.add_node("supervisor", supervisor)
workflow.add_node("double_number", double_number)
workflow.add_node("add_ten", add_ten)
workflow.add_node("square", square)
# workflow.add_edge(START, "supervisor")

# workflow.add_conditional_edges(
#     "supervisor",
#     route,
#     {
#         "double_number": "double_number",
#         "add_ten": "add_ten",
#         "square": "square",
#         "finish": END
#     }
# )


# workflow.add_edge("double_number", "supervisor")
# workflow.add_edge("add_ten", "supervisor")
# workflow.add_edge("square", "supervisor")

workflow.add_edge(START, "double_number")
workflow.add_edge("double_number", "add_ten")
workflow.add_edge("add_ten", "square")
workflow.add_edge("square", END)
app = workflow.compile()
result = app.invoke({
    "number": 5
})
print(result['squared'])
with Path(__file__).with_name("graph.png").open("wb") as f:
    f.write(app.get_graph().draw_mermaid_png())
