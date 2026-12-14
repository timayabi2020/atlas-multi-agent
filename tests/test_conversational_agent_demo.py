import unittest
import uuid
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from conversational_agent_demo import (
    SYSTEM_PROMPT,
    app,
    send_message,
    get_conversation_history,
    print_conversation_history,
)


class ConversationalAgentTests(unittest.TestCase):
    def test_helpers_preserve_history_and_isolate_threads_without_extra_model_calls(self):
        thread_a = str(uuid.uuid4())
        thread_b = str(uuid.uuid4())
        with patch("conversational_agent_demo.model") as model:
            self.assertEqual(get_conversation_history(thread_a), [])
            model.invoke.side_effect = [
                AIMessage(content="Hello, Tim."),
                AIMessage(content="Your name is Tim."),
            ]
            self.assertEqual(send_message(thread_a, "My name is Tim."), "Hello, Tim.")
            self.assertEqual(send_message(thread_a, "What is my name?"), "Your name is Tim.")
            history = get_conversation_history(thread_a)
            self.assertEqual(
                [(message.type, message.content) for message in history],
                [
                    ("human", "My name is Tim."),
                    ("ai", "Hello, Tim."),
                    ("human", "What is my name?"),
                    ("ai", "Your name is Tim."),
                ],
            )
            self.assertEqual(get_conversation_history(thread_b), [])
            with patch("builtins.print") as print_message:
                print_conversation_history(thread_a)
            self.assertEqual(
                [call.args for call in print_message.call_args_list],
                [
                    (f"\nConversation history ({thread_a}):",),
                    ("human", ":", "My name is Tim."),
                    ("ai", ":", "Hello, Tim."),
                    ("human", ":", "What is my name?"),
                    ("ai", ":", "Your name is Tim."),
                ],
            )
            self.assertEqual(model.invoke.call_count, 2)

    def test_history_persists_per_thread_without_storing_system_prompt(self):
        config_a = {"configurable": {"thread_id": str(uuid.uuid4())}}
        config_b = {"configurable": {"thread_id": str(uuid.uuid4())}}
        with patch("conversational_agent_demo.model") as model:
            model.invoke.side_effect = [
                AIMessage(content="Hello, Tim."),
                AIMessage(content="Your name is Tim."),
                AIMessage(content="I do not know your name."),
            ]
            app.invoke(
                {"messages": [HumanMessage(content="My name is Tim.")]},
                config=config_a,
            )
            result_a = app.invoke(
                {"messages": [HumanMessage(content="What is my name?")]},
                config=config_a,
            )
            result_b = app.invoke(
                {"messages": [HumanMessage(content="What is my name?")]},
                config=config_b,
            )

        calls = model.invoke.call_args_list
        self.assertEqual(len(calls), 3)
        self.assertEqual(
            [message.content for message in calls[1].args[0]],
            [SYSTEM_PROMPT, "My name is Tim.", "Hello, Tim.", "What is my name?"],
        )
        self.assertEqual(
            [message.content for message in calls[2].args[0]],
            [SYSTEM_PROMPT, "What is my name?"],
        )
        self.assertIsInstance(calls[1].args[0][0], SystemMessage)
        self.assertEqual(
            [message.type for message in result_a["messages"]],
            ["human", "ai", "human", "ai"],
        )
        self.assertEqual(len(result_b["messages"]), 2)
        self.assertEqual(app.get_state(config_a).values, result_a)
        self.assertEqual(app.get_state(config_b).values, result_b)


if __name__ == "__main__":
    unittest.main()
