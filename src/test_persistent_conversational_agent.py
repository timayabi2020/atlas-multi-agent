import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage

import persistent_conversational_agent as demo


class PersistentConversationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        database = patch.object(
            demo, "DB_PATH", str(Path(directory.name) / "conversations.db")
        )
        database.start()
        self.addCleanup(database.stop)

    def test_interleaved_conversations_persist_and_remain_isolated(self):
        with patch.object(demo, "model") as model:
            model.invoke.side_effect = [
                AIMessage(content="Hello, Tim."),
                AIMessage(content="Hello, Alex."),
                AIMessage(content="Your name is Tim."),
                AIMessage(content="Your name is Alex."),
            ]
            self.assertEqual(demo.send_message("thread_a", "My name is Tim."), "Hello, Tim.")
            self.assertEqual(demo.send_message("thread_b", "My name is Alex."), "Hello, Alex.")
            self.assertEqual(
                demo.send_message("thread_a", "What is my name?"), "Your name is Tim."
            )
            self.assertEqual(
                demo.send_message("thread_b", "What is my name?"), "Your name is Alex."
            )
        self.assertEqual(
            [message.content for message in model.invoke.call_args_list[2].args[0]],
            [demo.SYSTEM_PROMPT, "My name is Tim.", "Hello, Tim.", "What is my name?"],
        )
        self.assertEqual(
            [message.content for message in model.invoke.call_args_list[3].args[0]],
            [demo.SYSTEM_PROMPT, "My name is Alex.", "Hello, Alex.", "What is my name?"],
        )
        with patch.object(demo, "model") as model:
            for thread_id, name in (("thread_a", "Tim"), ("thread_b", "Alex")):
                history = demo.get_conversation_history(thread_id)
                self.assertEqual(
                    [(message.type, message.content) for message in history],
                    [
                        ("human", f"My name is {name}."),
                        ("ai", f"Hello, {name}."),
                        ("human", "What is my name?"),
                        ("ai", f"Your name is {name}."),
                    ],
                )
            model.invoke.assert_not_called()

    def test_new_thread_has_empty_history(self):
        with patch.object(demo, "model") as model:
            self.assertEqual(demo.get_conversation_history("new-thread"), [])
        model.invoke.assert_not_called()

    def test_same_user_demo_keeps_conversation_contexts_separate(self):
        introduction = "My name is Tim. I am a software engineer building Atlas, an AI platform."
        project = "I am planning a gardening app called Sprout."
        question = "What is my name and profession, and what am I building?"
        with (
            patch.object(demo, "model") as model,
            patch("builtins.print"),
        ):
            model.invoke.side_effect = [
                AIMessage(content="Hello, Tim."),
                AIMessage(content="Let's discuss Sprout."),
                AIMessage(content="You are Tim, a software engineer building Atlas."),
                AIMessage(content="You are planning Sprout; I do not know your name or profession."),
            ]
            demo.run_same_user_demo()

        calls = model.invoke.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertEqual(
            [message.content for message in calls[2].args[0]],
            [demo.SYSTEM_PROMPT, introduction, "Hello, Tim.", question],
        )
        self.assertEqual(
            [message.content for message in calls[3].args[0]],
            [demo.SYSTEM_PROMPT, project, "Let's discuss Sprout.", question],
        )
        threads = demo.list_conversations()
        self.assertEqual(len(threads), 2)
        self.assertTrue(all(thread.startswith("demo-user:") for thread in threads))
        for thread_id in threads:
            history = demo.get_conversation_history(thread_id)
            self.assertEqual(len(history), 4)
            self.assertEqual(
                [message.content for message in history if message.type == "human"],
                [introduction if ":atlas:" in thread_id else project, question],
            )

    def test_message_counts_and_isolation_after_every_turn(self):
        expected = {"thread_a": [], "thread_b": [], "thread_c": []}
        turns = [
            ("thread_a", "A first message"),
            ("thread_b", "B first message"),
            ("thread_a", "A second message"),
            ("thread_c", "C first message"),
            ("thread_b", "B second message"),
            ("thread_a", "A third message"),
        ]
        with patch.object(demo, "model") as model:
            for thread_id, text in turns:
                with self.subTest(thread_id=thread_id, text=text):
                    reply = f"Reply to {text}"
                    model.invoke.return_value = AIMessage(content=reply)
                    demo.send_message(thread_id, text)

                    request = model.invoke.call_args.args[0]
                    self.assertEqual(
                        [(message.type, message.content) for message in request],
                        [("system", demo.SYSTEM_PROMPT)]
                        + expected[thread_id]
                        + [("human", text)],
                    )
                    expected[thread_id].extend([("human", text), ("ai", reply)])
                    for saved_thread, messages in expected.items():
                        history = demo.get_conversation_history(saved_thread)
                        self.assertEqual(len(history), len(messages))
                        self.assertEqual(
                            [(message.type, message.content) for message in history],
                            messages,
                        )

        self.assertEqual(
            {thread_id: len(demo.get_conversation_history(thread_id)) for thread_id in expected},
            {"thread_a": 6, "thread_b": 4, "thread_c": 2},
        )
        self.assertEqual(model.invoke.call_count, len(turns))

    def test_menu_creates_lists_views_and_resumes_a_conversation(self):
        thread_id = "conversation:test-id"
        with (
            patch.object(demo, "uuid") as uuid_generator,
            patch("builtins.input", side_effect=[
                "1", "My name is Tim.", "exit",
                "3",
                "4", "missing-thread",
                "4", thread_id,
                "2", thread_id, "What is my name?", "exit",
                "5",
            ]),
            patch("builtins.print") as print_message,
            patch.object(demo, "model") as model,
        ):
            uuid_generator.uuid4.return_value = "test-id"
            model.invoke.side_effect = [
                AIMessage(content="Hello, Tim."),
                AIMessage(content="Your name is Tim."),
            ]
            demo.interactive_menu()
        self.assertEqual(model.invoke.call_count, 2)
        self.assertEqual(demo.list_conversations(), [thread_id])
        self.assertEqual(len(demo.get_conversation_history(thread_id)), 4)
        self.assertEqual(
            [message.content for message in model.invoke.call_args.args[0]],
            [demo.SYSTEM_PROMPT, "My name is Tim.", "Hello, Tim.", "What is my name?"],
        )
        print_message.assert_any_call("No saved conversation exists for thread 'missing-thread'.")
        print_message.assert_any_call("human", ":", "My name is Tim.")
        print_message.assert_any_call("Goodbye!")

    def test_menu_handles_invalid_options_and_empty_conversation_list(self):
        with (
            patch("builtins.input", side_effect=["invalid", "2", "3", "4", "5"]),
            patch("builtins.print") as print_message,
            patch.object(demo, "model") as model,
        ):
            demo.interactive_menu()
        model.invoke.assert_not_called()
        print_message.assert_any_call("Invalid option. Select a number from 1 to 5.")
        self.assertEqual(
            sum(call.args == ("No saved conversations.",) for call in print_message.call_args_list),
            3,
        )

    def test_empty_chat_is_not_saved_and_blank_messages_do_not_call_model(self):
        with (
            patch("builtins.input", side_effect=["  ", "exit"]),
            patch("builtins.print") as print_message,
            patch.object(demo, "model") as model,
        ):
            demo.chat_loop("empty-thread")
        model.invoke.assert_not_called()
        self.assertEqual(demo.list_conversations(), [])
        print_message.assert_any_call("Please enter a message.")

    def test_lists_unique_saved_threads_without_creating_conversations_from_reads(self):
        with patch.object(demo, "model") as model:
            self.assertEqual(demo.list_conversations(), [])
            demo.get_conversation_history("read-only-thread")
            model.invoke.return_value = AIMessage(content="Hello.")
            demo.send_message("thread_b", "Hello.")
            demo.send_message("thread_a", "Hello.")
            demo.send_message("thread_a", "Another turn.")
            self.assertEqual(demo.list_conversations(), ["thread_a", "thread_b"])
            self.assertEqual(model.invoke.call_count, 3)

    def test_conversation_recovers_across_separate_python_processes(self):
        writer = """
import sys
from unittest.mock import patch
from langchain_core.messages import AIMessage
import persistent_conversational_agent as demo
demo.DB_PATH = sys.argv[1]
with patch.object(demo, "model") as model:
    model.invoke.return_value = AIMessage(content="Hello, Tim.")
    demo.send_message("restart-thread", "My name is Tim. I am a software engineer.")
"""
        reader = """
import json
import sys
from unittest.mock import patch
from langchain_core.messages import AIMessage
import persistent_conversational_agent as demo
demo.DB_PATH = sys.argv[1]
assert demo.list_conversations() == ["restart-thread"]
assert len(demo.get_conversation_history("restart-thread")) == 2
with patch.object(demo, "model") as model:
    model.invoke.return_value = AIMessage(content="Your name is Tim; you are a software engineer.")
    demo.send_message("restart-thread", "What is my name and profession?")
    assert [message.content for message in model.invoke.call_args.args[0]] == [
        demo.SYSTEM_PROMPT,
        "My name is Tim. I am a software engineer.",
        "Hello, Tim.",
        "What is my name and profession?",
    ]
print(json.dumps([message.content for message in demo.get_conversation_history("restart-thread")]))
"""
        for code in (writer, reader):
            completed = subprocess.run(
                [sys.executable, "-c", code, demo.DB_PATH],
                cwd=Path(demo.__file__).parent,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
        history = json.loads(completed.stdout)
        self.assertEqual(len(history), 4)
        self.assertEqual(history[0], "My name is Tim. I am a software engineer.")
        self.assertEqual(history[-1], "Your name is Tim; you are a software engineer.")

    def test_third_thread_receives_no_identity_from_other_conversations(self):
        question = "What is my name and profession?"
        unknown_reply = "I do not have enough information about your name or profession."
        with patch.object(demo, "model") as model:
            model.invoke.side_effect = [
                AIMessage(content="Hello, Tim."),
                AIMessage(content="Hello, Alex."),
                AIMessage(content=unknown_reply),
            ]
            demo.send_message("thread_a", "My name is Tim. I am a software engineer.")
            demo.send_message("thread_b", "My name is Alex. I am a gardener.")
            history_a = demo.get_conversation_history("thread_a")
            history_b = demo.get_conversation_history("thread_b")
            self.assertEqual(demo.get_conversation_history("thread_c"), [])

            reply = demo.send_message("thread_c", question)

        self.assertEqual(reply, unknown_reply)
        self.assertEqual(
            [(message.type, message.content) for message in model.invoke.call_args.args[0]],
            [("system", demo.SYSTEM_PROMPT), ("human", question)],
        )
        self.assertEqual(
            [(message.type, message.content) for message in demo.get_conversation_history("thread_c")],
            [("human", question), ("ai", unknown_reply)],
        )
        self.assertEqual(demo.get_conversation_history("thread_a"), history_a)
        self.assertEqual(demo.get_conversation_history("thread_b"), history_b)


if __name__ == "__main__":
    unittest.main()
