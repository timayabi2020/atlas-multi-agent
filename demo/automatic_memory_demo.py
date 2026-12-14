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

DEMO_USERS = ("tim", "alex")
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

def _validate_user(user_id: str) -> None:
    if user_id not in DEMO_USERS:
        raise ValueError("Unknown demo user. Choose tim or alex.")


def _validate_thread(user_id: str, thread_id: str) -> None:
    _validate_user(user_id)
    owner, separator, conversation_id = thread_id.partition(":")
    if not separator or owner != user_id or not conversation_id.strip():
        raise ValueError("Thread does not belong to the specified user or has no conversation ID.")

def send_message(
        user_id: str,
        thread_id: str,
        message: str
) -> MessagesState:
    """Send a turn for a known demo user and return the updated conversation state."""
    _validate_thread(user_id, thread_id)
    config = {"configurable": {"thread_id": thread_id}}
    return app.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config,
            context=Context(user_id=user_id),
    )


if __name__ == "__main__":

    store = InMemoryStore()
    app = build_graph(store)

    for user_id, thread_id, message in (
        ("tim", "tim:conversation-001",
         "My name is Tim. I prefer Python and I am building Atlas."),
        ("alex", "alex:conversation-001",
         "My name is Alex. I prefer Rust and I am building NewsFinder."),
        ("alex", "alex:conversation-001",
         "I prefer PostgreSQL for my projects."),
        ("tim", "tim:conversation-002",
         "What is my name, preferred language and current project?"),
        ("alex", "alex:conversation-002",
         "What is my name, preferred language, current project and preferred database?"),
    ):
        print(f"\n[{thread_id}] User: {message}")
        result = send_message(user_id, thread_id, message)
        print("\nAssistant response:")
        print(result["messages"][-1].content)

    for user_id in DEMO_USERS:
        print(f"\nStored memories for {user_id}:")
        for memory in store.search((user_id,)):
            print(memory.namespace, memory.key, memory.value)