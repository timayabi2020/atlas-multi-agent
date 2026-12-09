from langgraph.graph import StateGraph, MessagesState
from langgraph.graph import START, END
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated
import operator

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)
from langchain_core.messages import RemoveMessage

class BasicState(TypedDict):
    messages: list

class AppendState(TypedDict):
    messages: Annotated[list, operator.add]

class ConversationState(MessagesState):
    pass


def greeting_node(state: MessagesState):
    return {
        "messages": [
            AIMessage(content="Hello! Nice to meet you!")
        ]
    }

if __name__ == "__main__":
    results = {}
    for schema in (BasicState, AppendState, ConversationState):
        workflow = StateGraph(schema)
        workflow.add_node("greeting", greeting_node, input_schema=schema)
        workflow.add_edge(START, "greeting")
        workflow.add_edge("greeting", END)
        app = workflow.compile()

        result = app.invoke({
            "messages": [
                HumanMessage(content="My name is Tim.")
            ]
        })
        results[schema.__name__] = result

        print(f"\n{schema.__name__} ({len(result['messages'])} messages):")
        for message in result["messages"]:
            print(message.type, ":", message.content)

    assert len(results["BasicState"]["messages"]) == 1
    assert len(results["AppendState"]["messages"]) == 2
    assert len(results["ConversationState"]["messages"]) == 2

    original = [
        HumanMessage(content="My name is Timothy", id="msg-001")
    ]
    updated = [
        HumanMessage(content="My name is Tim", id="msg-002")
    ]
    result = add_messages(original, updated)

    print("\nMessage identity experiment:")
    print("Original:", [(message.id, message.content) for message in original])
    print("Updated:", [(message.id, message.content) for message in result])
    print("Message count:", len(result))

    corrected = [
        HumanMessage(
            content="My name is Tim",
            id="msg-001"
        )
    ]

    replaced = add_messages(original, corrected)

    assert len(replaced) == 1
    assert replaced[0].content == "My name is Tim"
    assert replaced[0].id == "msg-001"

    remaining = add_messages(result, [RemoveMessage(id="msg-001")])

    assert len(remaining) == 1
    assert remaining[0].id == "msg-002"
    assert remaining[0].content == "My name is Tim"

    print("\nAfter removing msg-001:")
    for message in remaining:
        print(message.id, ":", message.content)
    print("Message count:", len(remaining))
