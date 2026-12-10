from typing import NotRequired

from langgraph.graph import MessagesState
from langchain_core.messages import HumanMessage

from memory_extraction_agent import (
    ExtractionResult,
    extract_memories
)

from memory_persistence_demo import persist_memories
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
    """Build the extraction-to-persistence graph with thread-scoped checkpoints."""
    workflow = StateGraph(
        AgentState,
        context_schema=Context,
    )
    workflow.add_node("extract_memory", extract_memory_node)
    workflow.add_node("persist_memory", persist_memory_node)
    workflow.add_edge(START, "extract_memory")
    workflow.add_edge("extract_memory", "persist_memory")
    workflow.add_edge("persist_memory", END)
    return workflow.compile(
        checkpointer=InMemorySaver(),
        store=store,
    )


if __name__ == "__main__":

    store = InMemoryStore()

    runtime = Runtime(
        context=Context(user_id="tim"),
        store=store
    )

    state: AgentState = {
        "messages": [
            HumanMessage(
                content="I prefer Python for my AI projects."
            )
        ]
    }

    # Step 1: Extract memories
    extraction_update = extract_memory_node(state)

    # Step 2: Update the state manually
    state.update(extraction_update)

    # Step 3: Persist memories
    persist_memory_node(state, runtime)

    # Step 4: Inspect the store
    print("\nStored memories:")

    for memory in store.search(("tim",)):
        print(memory.namespace)
        print(memory.key)
        print(memory.value)