import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.messages import HumanMessage, AnyMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = ChatGroq(
    model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0
)

SYSTEM_PROMPT = """
You are a helpful conversational assistant.
Use the conversation history to maintain context.
Do not invent information about the user.
If information is unavailable, say so.
"""



def chatbot(state: MessagesState):
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ]
    response = model.invoke(messages)
    return {"messages": [response]}

def send_message(thread_id: str, message: str) -> str:
    """Send a new turn and return the assistant's text reply."""
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke(
        {"messages": [HumanMessage(content=message)]},
        config=config,
    )
    content = result["messages"][-1].content
    if not isinstance(content, str):
        raise TypeError("The assistant reply must be a string.")
    return content

def get_conversation_history(thread_id: str) -> list[AnyMessage]:
    """Read saved messages without running the graph; new threads return an empty list."""
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = app.get_state(config)
    return list(snapshot.values.get("messages", []))

def print_conversation_history(thread_id: str) -> None:
    """Display the saved messages for a conversation."""
    print(f"\nConversation history ({thread_id}):")
    for message in get_conversation_history(thread_id):
        print(message.type, ":", message.content)

workflow = StateGraph(MessagesState)
workflow.add_node("chatbot", chatbot)
workflow.add_edge(START, "chatbot")
workflow.add_edge("chatbot", END)

memory = InMemorySaver()
app = workflow.compile(checkpointer=memory)


if __name__ == "__main__":
    thread_id = "conversation-001"

    for text in (
        "My name is Tim.",
        "I am building an AI platform called Atlas.",
        "What is my name and what am I building?",
    ):
        reply = send_message(thread_id, text)
        print("User:", text)
        print("Assistant:", reply)

    print_conversation_history(thread_id)
    history = get_conversation_history(thread_id)

    assert len(history) == 6  # 3 user messages + 3 assistant replies
    assert [message.type for message in history] == [
        "human", "ai",
        "human", "ai",
        "human", "ai"
    ]

    assert not any(
        isinstance(message, SystemMessage)
        for message in history
    )

    while True:
        message = input("You: ")
        if message.lower().strip() == "exit":
            break
        response = send_message(
            "interactive-001",
            message
        )

        print(f"AI: {response}")