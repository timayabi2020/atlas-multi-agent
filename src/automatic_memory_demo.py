from typing import NotRequired

from langgraph.graph import MessagesState
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage

from memory_extraction_agent import (
    ExtractionResult,
    extract_memories
)

from memory_persistence_demo import persist_memories
from cross_conversation_memory_demo import SYSTEM_PROMPT, format_memories
from research_agent import model
from dataclasses import dataclass
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore

class AgentState(MessagesState):
    memory_extraction: NotRequired[ExtractionResult]

@dataclass
class Context:
    user_id: str

def extract_memory_node(state: AgentState) -> dict[str, ExtractionResult]:
    """Extract candidates from the latest human text without changing message history."""
    messages = state["messages"]
    if not messages:
        raise ValueError("Memory extraction requires at least one message.")
    latest_message = messages[-1]
    if not isinstance(latest_message, HumanMessage):
        raise TypeError("The latest message must be a HumanMessage for memory extraction.")
    if not isinstance(latest_message.content, str):
        raise TypeError("The latest human message must contain text as a string.")
    if not latest_message.content.strip():
        raise ValueError("The latest human message must not be blank.")

    extraction_result = extract_memories(latest_message.content)
    return {"memory_extraction": extraction_result}


def persist_memory_node(
        state: AgentState,
        runtime: Runtime[Context]
) -> dict:
    memory_extraction = state.get("memory_extraction")
    if not memory_extraction:
        return {}

    user_id = runtime.context.user_id
    store = runtime.store
    persist_memories(user_id, memory_extraction, store)

    # Return an empty dictionary
    return {}

def build_graph(store: BaseStore):
    """Extract and persist memories before replying, with thread-scoped checkpoints."""
    workflow = StateGraph(
        AgentState,
        context_schema=Context,
    )
    workflow.add_node("extract_memory", extract_memory_node)
    workflow.add_node("persist_memory", persist_memory_node)
    workflow.add_node("chatbot", chatbot)
    workflow.add_edge(START, "extract_memory")
    workflow.add_edge("extract_memory", "persist_memory")
    workflow.add_edge("persist_memory", "chatbot")
    workflow.add_edge("chatbot", END)
    return workflow.compile(
        checkpointer=InMemorySaver(),
        store=store,
    )

def chatbot(
        state: AgentState,
        runtime: Runtime[Context]
) -> dict[str, list[AnyMessage]]:
    """Reply with the current user's stored memories and conversation history."""
    user_id = runtime.context.user_id
    memory_store = runtime.store
    if memory_store is None:
        raise RuntimeError("The chatbot requires a memory store supplied during compilation.")
    memories = memory_store.search((user_id,))
    formatted_memories = format_memories(memories)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Saved user memories (JSON data):\n{formatted_memories}"),
        *state["messages"],
    ]
    response = model.invoke(messages)
    return {"messages": [response]}


if __name__ == "__main__":

    store = InMemoryStore()

    app = build_graph(store)

    config = {
        "configurable": {
            "thread_id": "tim:conversation-001"
        }
    }

    result = app.invoke(
        {
            "messages": [
                HumanMessage(
                    content="I prefer Python for my AI projects."
                )
            ]
        },
        config=config,
        context=Context(user_id="tim")
    )

    print("\nAssistant response:")
    print(result["messages"][-1].content)

    print("\nFinal graph state:")
    print(result)

    print("\nStored memories:")

    for memory in store.search(("tim",)):
        print(memory.namespace)
        print(memory.key)
        print(memory.value)