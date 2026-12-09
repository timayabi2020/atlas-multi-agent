import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately

import conversation_summary_demo as demo


class SummaryLifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        database = patch.object(demo, "DB_PATH", str(Path(directory.name) / "conversations.db"))
        database.start()
        self.addCleanup(database.stop)
        model = patch.object(demo, "model")
        self.model = model.start()
        self.addCleanup(model.stop)
        printing = patch("builtins.print")
        printing.start()
        self.addCleanup(printing.stop)
        self.initial_messages = [
            "My name is Tim.",
            "I am building Atlas using SQLite.",
            "Let's discuss testing.",
            "What metrics should I track?",
            "What is my name, what am I building, and which database am I using?",
        ]

    def test_recall_name_atlas_and_sqlite_from_summary_without_original_messages(self):
        summary = "Tim is building Atlas using SQLite."

        def respond(messages):
            if messages[0].content == demo.SUMMARY_SYSTEM_PROMPT:
                self.assertEqual(
                    [message.content for message in messages[2:] if isinstance(message, HumanMessage)],
                    self.initial_messages[:2],
                )
                return AIMessage(content=summary)
            if messages[-1].content == self.initial_messages[-1]:
                self.assertEqual(
                    messages[1].content,
                    f"Conversation summary (historical data):\n{summary}",
                )
                contents = [message.content for message in messages]
                for introduction in self.initial_messages[:2]:
                    self.assertNotIn(introduction, contents)
                return AIMessage(content="Your name is Tim and you are building Atlas using SQLite.")
            return AIMessage(content="Acknowledged.")

        self.model.invoke.side_effect = respond
        for message in self.initial_messages:
            reply = demo.send_message("recall-thread", message)
        self.assertEqual(reply, "Your name is Tim and you are building Atlas using SQLite.")
        self.assertEqual(demo.get_conversation_summary("recall-thread"), summary)
        self.assertEqual(len(demo.get_conversation_history("recall-thread")), 10)

    def test_multiple_cycles_incrementally_summarize_each_older_message_once(self):
        summaries = [
            "Tim is building Atlas using SQLite.",
            "Tim is building Atlas using SQLite; testing and metrics were discussed.",
            "Tim is building Atlas using SQLite; testing, metrics, and deployment were discussed.",
        ]
        summary_requests = []

        def respond(messages):
            if messages[0].content == demo.SUMMARY_SYSTEM_PROMPT:
                summary_requests.append(messages)
                return AIMessage(content=summaries[len(summary_requests) - 1])
            return AIMessage(content="Acknowledged.")

        self.model.invoke.side_effect = respond
        questions = self.initial_messages + [
            "Let's discuss deployment.",
            "What environments should I use?",
            "Let's discuss monitoring.",
            "What have we decided?",
        ]
        counts = []
        for question in questions:
            demo.send_message("cycles-thread", question)
            counts.append(demo.get_memory_statistics("cycles-thread")["summarized_message_count"])

        self.assertEqual(counts, [0, 0, 0, 0, 4, 4, 8, 8, 12])
        self.assertEqual(len(summary_requests), 3)
        history = demo.get_conversation_history("cycles-thread")
        for cycle, request in enumerate(summary_requests):
            with self.subTest(cycle=cycle):
                previous = "" if cycle == 0 else summaries[cycle - 1]
                self.assertEqual(request[1].content, f"Existing conversation summary:\n{previous}")
                self.assertEqual(request[2:], history[cycle * 4:(cycle + 1) * 4])
        self.assertEqual(
            [message.content for message in history],
            [content for question in questions for content in (question, "Acknowledged.")],
        )
        self.assertEqual(demo.get_conversation_summary("cycles-thread"), summaries[-1])

    def test_sqlite_to_postgresql_correction_updates_the_persisted_summary(self):
        old_summary = "Tim is building Atlas using SQLite."
        corrected_summary = "Tim is building Atlas. His current database preference is PostgreSQL."
        correction = "Correction: I now prefer PostgreSQL instead of SQLite for Atlas."
        question = "Which database do I currently prefer for Atlas?"
        summary_requests = []

        def respond(messages):
            if messages[0].content == demo.SUMMARY_SYSTEM_PROMPT:
                summary_requests.append(messages)
                new_contents = [message.content for message in messages[2:]]
                return AIMessage(
                    content=corrected_summary if correction in new_contents else old_summary
                )
            if messages[-1].content == correction:
                self.assertIn(old_summary, messages[1].content)
                self.assertEqual(messages[-1].content, correction)
            if messages[-1].content == question:
                self.assertEqual(
                    messages[1].content,
                    f"Conversation summary (historical data):\n{corrected_summary}",
                )
                self.assertNotIn(correction, [message.content for message in messages])
                return AIMessage(content="You currently prefer PostgreSQL for Atlas.")
            return AIMessage(content="Acknowledged.")

        self.model.invoke.side_effect = respond
        for message in self.initial_messages:
            demo.send_message("correction-thread", message)
        demo.send_message("correction-thread", correction)
        self.assertEqual(demo.get_conversation_summary("correction-thread"), old_summary)
        for message in ("Let's discuss deployment.", "Let's discuss monitoring.", question):
            reply = demo.send_message("correction-thread", message)

        self.assertEqual(len(summary_requests), 3)
        correction_request = summary_requests[-1]
        self.assertEqual(
            correction_request[1].content,
            f"Existing conversation summary:\n{old_summary}",
        )
        self.assertIn(correction, [message.content for message in correction_request[2:]])
        self.assertEqual(reply, "You currently prefer PostgreSQL for Atlas.")
        self.assertEqual(demo.get_conversation_summary("correction-thread"), corrected_summary)
        history = demo.get_conversation_history("correction-thread")
        self.assertEqual(history[2].content, "I am building Atlas using SQLite.")
        self.assertEqual(history[10].content, correction)
        self.assertEqual(len(history), 18)

    def test_summarization_failure_preserves_persisted_summary_and_watermark(self):
        summary = "Tim is building Atlas using SQLite."

        def respond(messages):
            if messages[0].content == demo.SUMMARY_SYSTEM_PROMPT:
                return AIMessage(content=summary)
            return AIMessage(content="Acknowledged.")

        self.model.invoke.side_effect = respond
        for message in self.initial_messages + ["Let's discuss deployment."]:
            demo.send_message("failure-thread", message)
        previous_history = demo.get_conversation_history("failure-thread")
        previous_summary = demo.get_conversation_summary("failure-thread")
        previous_watermark = demo.get_memory_statistics("failure-thread")["summarized_message_count"]
        self.assertEqual(previous_summary, summary)
        self.assertEqual(previous_watermark, 4)
        calls_before_failure = self.model.invoke.call_count
        self.model.invoke.side_effect = RuntimeError("Summarization provider unavailable")

        with self.assertRaisesRegex(RuntimeError, "Summarization provider unavailable"):
            demo.send_message("failure-thread", "What environments should I use?")

        self.assertEqual(self.model.invoke.call_count, calls_before_failure + 1)
        self.assertEqual(
            self.model.invoke.call_args.args[0][0].content,
            demo.SUMMARY_SYSTEM_PROMPT,
        )
        self.assertEqual(demo.get_conversation_summary("failure-thread"), previous_summary)
        self.assertEqual(
            demo.get_memory_statistics("failure-thread")["summarized_message_count"],
            previous_watermark,
        )
        history_after_failure = demo.get_conversation_history("failure-thread")
        self.assertEqual(history_after_failure[:-1], previous_history)
        self.assertIsInstance(history_after_failure[-1], HumanMessage)
        self.assertEqual(history_after_failure[-1].content, "What environments should I use?")

    def test_summary_and_progress_recover_in_a_new_python_process(self):
        header = """
import contextlib
import io
import json
import sys
from unittest.mock import patch
from langchain_core.messages import AIMessage
import conversation_summary_demo as demo
demo.DB_PATH = sys.argv[1]
"""
        writer = header + """
def respond(messages):
    if messages[0].content == demo.SUMMARY_SYSTEM_PROMPT:
        return AIMessage(content="Tim is building Atlas using SQLite.")
    return AIMessage(content="Acknowledged.")

with patch.object(demo, "model") as model, contextlib.redirect_stdout(io.StringIO()):
    model.invoke.side_effect = respond
    for text in (
        "My name is Tim.", "I am building Atlas using SQLite.", "Let's discuss testing.",
        "What metrics should I track?", "Let's discuss deployment.",
    ):
        demo.send_message("restart-thread", text)
print(json.dumps({
    "summary": demo.get_conversation_summary("restart-thread"),
    "count": demo.get_memory_statistics("restart-thread")["summarized_message_count"],
    "history": [message.content for message in demo.get_conversation_history("restart-thread")],
}))
"""
        reader = header + """
before_summary = demo.get_conversation_summary("restart-thread")
before_count = demo.get_memory_statistics("restart-thread")["summarized_message_count"]
with patch.object(demo, "model") as model, contextlib.redirect_stdout(io.StringIO()):
    model.invoke.return_value = AIMessage(content="You are Tim, building Atlas using SQLite.")
    demo.send_message("restart-thread", "What is my name, project, and database preference?")
    supplied = [message.content for message in model.invoke.call_args.args[0]]
    calls = model.invoke.call_count
print(json.dumps({
    "before_summary": before_summary,
    "before_count": before_count,
    "summary": demo.get_conversation_summary("restart-thread"),
    "count": demo.get_memory_statistics("restart-thread")["summarized_message_count"],
    "history": [message.content for message in demo.get_conversation_history("restart-thread")],
    "supplied": supplied,
    "calls": calls,
}))
"""
        results = []
        for code in (writer, reader):
            completed = subprocess.run(
                [sys.executable, "-c", code, demo.DB_PATH],
                cwd=Path(demo.__file__).parent,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
            results.append(json.loads(completed.stdout))
        written, restored = results
        self.assertEqual(written["summary"], "Tim is building Atlas using SQLite.")
        self.assertEqual(written["count"], 4)
        self.assertEqual(restored["before_summary"], written["summary"])
        self.assertEqual(restored["before_count"], written["count"])
        self.assertEqual(restored["summary"], written["summary"])
        self.assertEqual(restored["count"], written["count"])
        self.assertEqual(restored["calls"], 1)
        self.assertEqual(
            restored["supplied"][1],
            "Conversation summary (historical data):\nTim is building Atlas using SQLite.",
        )
        self.assertNotIn("My name is Tim.", restored["supplied"])
        self.assertNotIn("I am building Atlas using SQLite.", restored["supplied"])
        self.assertEqual(len(written["history"]), 10)
        self.assertEqual(restored["history"][:10], written["history"])
        self.assertEqual(len(restored["history"]), 12)


class MemoryInspectionTests(unittest.TestCase):
    def test_unknown_thread_has_empty_memory_without_creating_a_conversation(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo, "DB_PATH", str(Path(directory) / "conversations.db")),
            patch.object(demo, "model") as model,
        ):
            self.assertEqual(demo.get_conversation_summary("unknown-thread"), "")
            self.assertEqual(demo.get_memory_statistics("unknown-thread"), {
                "message_count": 0,
                "summary_length": 0,
                "summarized_message_count": 0,
                "unsummarized_message_count": 0,
                "history_tokens": 0,
                "unsummarized_tokens": 0,
                "summary_tokens": 0,
            })
            self.assertEqual(demo.list_conversations(), [])
            model.invoke.assert_not_called()

    def test_history_before_summarization_is_all_unsummarized(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo, "DB_PATH", str(Path(directory) / "conversations.db")),
            patch.object(demo, "model") as model,
            patch("builtins.print"),
        ):
            model.invoke.return_value = AIMessage(content="Hello!")
            demo.send_message("new-thread", "My name is Tim.")
            calls_before_inspection = model.invoke.call_count
            self.assertEqual(demo.get_conversation_summary("new-thread"), "")
            stats = demo.get_memory_statistics("new-thread")
            self.assertEqual(stats["message_count"], 2)
            self.assertEqual(stats["summarized_message_count"], 0)
            self.assertEqual(stats["unsummarized_message_count"], 2)
            self.assertEqual(stats["summary_length"], 0)
            self.assertEqual(stats["summary_tokens"], 0)
            self.assertGreater(stats["history_tokens"], 0)
            self.assertEqual(stats["unsummarized_tokens"], stats["history_tokens"])
            self.assertEqual(model.invoke.call_count, calls_before_inspection)


class InteractiveSummaryTests(unittest.TestCase):
    def test_inspection_options_handle_missing_conversations_and_unknown_ids(self):
        for option in ("6", "7"):
            for conversations, answers, expected in (
                ([], [option, "5"], "No saved conversations."),
                (["saved-thread"], [option, "unknown-thread", "5"],
                 "No saved conversation exists for thread 'unknown-thread'."),
            ):
                with self.subTest(option=option, conversations=conversations):
                    with (
                        patch.object(demo, "list_conversations", return_value=conversations),
                        patch.object(demo, "get_conversation_summary") as summary,
                        patch.object(demo, "get_memory_statistics") as statistics,
                        patch("builtins.input", side_effect=answers),
                        patch("builtins.print") as print_message,
                    ):
                        demo.interactive_menu()
                    print_message.assert_any_call(expected)
                    summary.assert_not_called()
                    statistics.assert_not_called()

    def test_summary_option_explains_when_no_summary_exists(self):
        with (
            patch.object(demo, "list_conversations", return_value=["new-thread"]),
            patch.object(demo, "get_conversation_summary", return_value="") as summary,
            patch.object(demo, "model") as model,
            patch("builtins.input", side_effect=["6", "new-thread", "5"]),
            patch("builtins.print") as print_message,
        ):
            demo.interactive_menu()
        summary.assert_called_once_with("new-thread")
        print_message.assert_any_call("No summary has been generated yet.")
        model.invoke.assert_not_called()

    def test_menu_summarizes_resumes_and_starts_a_fresh_isolated_thread(self):
        summary = "Tim is building Atlas."

        def respond(messages):
            if messages[0].content == demo.SUMMARY_SYSTEM_PROMPT:
                return AIMessage(content=summary)
            return AIMessage(content="Test reply.")

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(demo, "DB_PATH", str(Path(directory) / "conversations.db")),
            patch.object(demo, "uuid") as uuid_generator,
            patch.object(demo, "model") as model,
            patch("builtins.print") as print_message,
        ):
            uuid_generator.uuid4.side_effect = ["fresh-a", "fresh-b"]
            model.invoke.side_effect = respond
            with patch("builtins.input", side_effect=[
                "1",
                "My name is Tim.",
                "I am building Atlas.",
                "Let's discuss testing.",
                "What metrics should I track?",
                "What is my name and what am I building?",
                "exit",
                "5",
            ]):
                demo.interactive_menu()

            print_message.assert_any_call("Summarized messages [0:4):", summary)
            with demo.SqliteSaver.from_conn_string(demo.DB_PATH) as memory:
                app = demo.workflow.compile(checkpointer=memory)
                saved = app.get_state({
                    "configurable": {"thread_id": "conversation:fresh-a"}
                }).values
            self.assertEqual(saved["summary"], summary)
            self.assertEqual(saved["summarized_message_count"], 4)
            self.assertEqual(len(saved["messages"]), 10)
            original_history = deepcopy(saved["messages"])
            calls_before_inspection = model.invoke.call_count
            self.assertEqual(demo.get_conversation_summary("conversation:fresh-a"), summary)
            self.assertEqual(demo.get_memory_statistics("conversation:fresh-a"), {
                "message_count": 10,
                "summary_length": len(summary),
                "summarized_message_count": 4,
                "unsummarized_message_count": 6,
                "history_tokens": count_tokens_approximately(original_history),
                "unsummarized_tokens": count_tokens_approximately(original_history[4:]),
                "summary_tokens": count_tokens_approximately([
                    HumanMessage(content=f"Conversation summary (historical data):\n{summary}")
                ]),
            })
            self.assertEqual(model.invoke.call_count, calls_before_inspection)
            with patch("builtins.input", side_effect=[
                "6", "conversation:fresh-a",
                "7", "conversation:fresh-a",
                "5",
            ]):
                demo.interactive_menu()
            print_message.assert_any_call(summary)
            print_message.assert_any_call("Message count: 10")
            print_message.assert_any_call("Summarized message count: 4")
            print_message.assert_any_call("Unsummarized message count: 6")
            print_message.assert_any_call(f"Summary length: {len(summary)}")
            self.assertEqual(model.invoke.call_count, calls_before_inspection)
            summary_input = model.invoke.call_args_list[4].args[0]
            self.assertEqual(
                [message.content for message in summary_input[2:]],
                [message.content for message in original_history[:4]],
            )
            self.assertIn(
                summary,
                model.invoke.call_args.args[0][1].content,
            )

            with patch("builtins.input", side_effect=[
                "2",
                "conversation:fresh-a",
                "What am I building?",
                "exit",
                "1",
                "Who am I?",
                "exit",
                "5",
            ]):
                demo.interactive_menu()

            resumed_input = model.invoke.call_args_list[-2].args[0]
            self.assertEqual(
                resumed_input[1].content,
                f"Conversation summary (historical data):\n{summary}",
            )
            self.assertEqual(
                [(message.type, message.content) for message in model.invoke.call_args.args[0]],
                [("system", demo.SYSTEM_PROMPT), ("human", "Who am I?")],
            )
            restored_history = demo.get_conversation_history("conversation:fresh-a")
            self.assertEqual(restored_history[:10], original_history)
            self.assertEqual(len(restored_history), 12)
            self.assertEqual(len(demo.get_conversation_history("conversation:fresh-b")), 2)
            self.assertEqual(demo.get_conversation_summary("conversation:fresh-b"), "")
            self.assertEqual(demo.get_memory_statistics("conversation:fresh-b")["summary_tokens"], 0)
            self.assertEqual(
                demo.list_conversations(),
                ["conversation:fresh-a", "conversation:fresh-b"],
            )


class ChatbotTests(unittest.TestCase):
    def test_summary_and_recent_history_share_the_1500_token_budget(self):
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="Background " * 320),
                AIMessage(content="Understood."),
                HumanMessage(content="What should I do next?"),
            ],
            "summary": "s" * 3800,
        }
        summary_message = HumanMessage(
            content=f"Conversation summary (historical data):\n{state['summary']}"
        )
        self.assertLessEqual(count_tokens_approximately(state["messages"]), 1500)
        self.assertGreater(
            count_tokens_approximately([summary_message, *state["messages"]]),
            1500,
        )
        with (
            patch.object(demo, "MAX_CONTEXT_TOKENS", 1500),
            patch.object(demo, "model") as model,
            patch("builtins.print"),
        ):
            model.invoke.return_value = AIMessage(content="Next step.")
            demo.chatbot(state)
        memory_context = model.invoke.call_args.args[0][1:]
        self.assertEqual(memory_context[0], summary_message)
        self.assertIs(memory_context[-1], state["messages"][-1])
        self.assertLessEqual(count_tokens_approximately(memory_context), 1500)

    def test_uses_summary_and_trimmed_unsummarized_history_without_mutation(self):
        state: demo.AgentState = {
            "messages": [
                HumanMessage(content="My name is Tim. I am building Atlas."),
                AIMessage(content="Hello, Tim."),
                HumanMessage(content="Discuss testing. " * 100),
                AIMessage(content="Write focused tests. " * 100),
                HumanMessage(content="What is my name and what am I building?"),
            ],
            "summary": "The user is Tim, building Atlas.",
            "summarized_message_count": 2,
        }
        original = deepcopy(state)
        summary_message = HumanMessage(
            content=f"Conversation summary (historical data):\n{state['summary']}"
        )
        budget = count_tokens_approximately([summary_message, state["messages"][-1]])
        reply = AIMessage(content="You are Tim, building Atlas.")
        with (
            patch.object(demo, "MAX_CONTEXT_TOKENS", budget),
            patch.object(demo, "select_context", wraps=demo.select_context) as select,
            patch.object(demo, "model") as model,
            patch("builtins.print"),
        ):
            model.invoke.return_value = reply
            result = demo.chatbot(state)
        select.assert_called_once_with(
            state["messages"][2:],
            max_tokens=budget - count_tokens_approximately([summary_message]),
        )
        model.invoke.assert_called_once()
        supplied = model.invoke.call_args.args[0]
        self.assertEqual(supplied, [
            SystemMessage(content=demo.SYSTEM_PROMPT),
            summary_message,
            state["messages"][-1],
        ])
        self.assertLessEqual(count_tokens_approximately(supplied[1:]), budget)
        self.assertEqual(result, {"messages": [reply]})
        self.assertEqual(state, original)

    def test_first_turn_works_without_summary_fields(self):
        question = HumanMessage(content="Hello")
        reply = AIMessage(content="Hello!")
        state: demo.AgentState = {"messages": [question]}
        with patch.object(demo, "model") as model, patch("builtins.print"):
            model.invoke.return_value = reply
            result = demo.chatbot(state)
        model.invoke.assert_called_once_with([
            SystemMessage(content=demo.SYSTEM_PROMPT),
            question,
        ])
        self.assertEqual(result, {"messages": [reply]})

    def test_rejects_summary_or_latest_question_that_cannot_fit(self):
        summary = "Tim is building Atlas."
        question = HumanMessage(content="What am I building?")
        summary_tokens = count_tokens_approximately([
            HumanMessage(content=f"Conversation summary (historical data):\n{summary}")
        ])
        for budget, error in (
            (summary_tokens, "summary leaves no token budget"),
            (summary_tokens + count_tokens_approximately([question]) - 1, "Latest human message"),
        ):
            with self.subTest(budget=budget):
                state: demo.AgentState = {"messages": [question], "summary": summary}
                original = deepcopy(state)
                with (
                    patch.object(demo, "MAX_CONTEXT_TOKENS", budget),
                    patch.object(demo, "model") as model,
                ):
                    with self.assertRaisesRegex(ValueError, error):
                        demo.chatbot(state)
                model.invoke.assert_not_called()
                self.assertEqual(state, original)


class SummarizeMessagesTests(unittest.TestCase):
    def test_sends_existing_summary_and_all_new_messages_without_mutating_them(self):
        messages = [
            message
            for index in range(5)
            for message in (
                HumanMessage(content=f"Requirement {index}"),
                AIMessage(content=f"Suggestion {index}"),
            )
        ]
        original = deepcopy(messages)
        for existing_summary in ("", "Tim is building Atlas."):
            with self.subTest(existing_summary=existing_summary):
                with patch.object(demo, "model") as model:
                    model.invoke.return_value = AIMessage(content="  Updated summary.\n")
                    result = demo.summarize_messages(existing_summary, messages)

                self.assertEqual(result, "Updated summary.")
                model.invoke.assert_called_once()
                supplied = model.invoke.call_args.args[0]
                self.assertIsInstance(supplied[0], SystemMessage)
                self.assertEqual(supplied[0].content, demo.SUMMARY_SYSTEM_PROMPT)
                self.assertIsInstance(supplied[1], HumanMessage)
                self.assertEqual(
                    supplied[1].content,
                    f"Existing conversation summary:\n{existing_summary}",
                )
                self.assertEqual(supplied[2:], messages)
                self.assertEqual(messages, original)

    def test_rejects_non_text_or_blank_summary(self):
        for content, error in (
            ([{"type": "text", "text": "Block summary"}], TypeError),
            (" \n ", ValueError),
        ):
            with self.subTest(content=content):
                with patch.object(demo, "model") as model:
                    model.invoke.return_value = AIMessage(content=content)
                    with self.assertRaisesRegex(error, "conversation summary"):
                        demo.summarize_messages(
                            "Previous summary.",
                            [HumanMessage(content="New fact.")],
                        )


class SummarizeNodeTests(unittest.TestCase):
    def test_summarizes_only_new_complete_turns_and_returns_state_updates(self):
        messages = [
            message
            for index in range(5)
            for message in (
                HumanMessage(content=f"Question {index}"),
                AIMessage(content=f"Answer {index}"),
            )
        ]
        for existing_summary, start in (("", 0), ("Earlier summary.", 2)):
            for pending_question in (False, True):
                with self.subTest(start=start, pending_question=pending_question):
                    history = messages + (
                        [HumanMessage(content="Latest question")] if pending_question else []
                    )
                    state: demo.AgentState = {"messages": history}
                    if start:
                        state.update(summary=existing_summary, summarized_message_count=start)
                    original = deepcopy(state)
                    with patch.object(demo, "summarize_messages", return_value="Updated summary.") as summarize:
                        result = demo.summarize_node(state)
                    summarize.assert_called_once_with(existing_summary, history[start:6])
                    self.assertEqual(result, {
                        "summary": "Updated summary.",
                        "summarized_message_count": 6,
                    })
                    self.assertEqual(state, original)

    def test_rejects_missing_complete_turns_without_calling_model(self):
        for messages, start in (
            ([], 0),
            ([HumanMessage(content="Question") for _ in range(9)], 0),
            ([HumanMessage(content="Question"), AIMessage(content="Answer")], 2),
            ([
                HumanMessage(content="Look up Atlas."),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "search", "args": {}, "id": "search-1"}],
                ),
                *[HumanMessage(content="Recent question") for _ in range(4)],
            ], 0),
        ):
            with self.subTest(count=len(messages), start=start):
                with patch.object(demo, "summarize_messages") as summarize:
                    with self.assertRaisesRegex(ValueError, "No older complete"):
                        demo.summarize_node({
                            "messages": messages,
                            "summarized_message_count": start,
                        })
                summarize.assert_not_called()

    def test_summary_failure_does_not_advance_count_or_change_history(self):
        state: demo.AgentState = {
            "messages": [
                message
                for _ in range(4)
                for message in (HumanMessage(content="Question"), AIMessage(content="Answer"))
            ],
            "summary": "Earlier summary.",
            "summarized_message_count": 2,
        }
        original = deepcopy(state)
        with patch.object(demo, "summarize_messages", side_effect=RuntimeError("Model failed")):
            with self.assertRaisesRegex(RuntimeError, "Model failed"):
                demo.summarize_node(state)
        self.assertEqual(state, original)


class ShouldSummarizeTests(unittest.TestCase):
    def test_requires_threshold_and_unsummarized_complete_turns(self):
        turns = [
            message
            for index in range(4)
            for message in (
                HumanMessage(content=f"Question {index}"),
                AIMessage(content=f"Answer {index}"),
            )
        ]
        questions = [HumanMessage(content=f"Question {index}") for index in range(9)]
        for messages, already_summarized, expected in (
            ([], 0, "chatbot"),
            (turns[:7], 0, "chatbot"),
            (turns, 0, "summarize"),
            (turns + questions[:1], 0, "summarize"),
            (questions, 0, "chatbot"),
            (turns + questions[:8], 8, "chatbot"),
            (turns + turns, 8, "summarize"),
            (turns, 4, "chatbot"),
        ):
            with self.subTest(
                count=len(messages),
                already_summarized=already_summarized,
                expected=expected,
            ):
                state: demo.AgentState = {
                    "messages": messages,
                    "summarized_message_count": already_summarized,
                }
                original = deepcopy(state)
                self.assertEqual(demo.should_summarize(state), expected)
                self.assertEqual(state, original)

    def test_does_not_split_turn_at_recent_window_boundary(self):
        questions = [HumanMessage(content=f"Question {index}") for index in range(8)]
        for question_count, expected in ((4, "summarize"), (5, "chatbot")):
            with self.subTest(question_count=question_count):
                messages = (
                    questions[:question_count]
                    + [AIMessage(content="Complete answer")]
                    + questions[question_count:]
                )
                self.assertEqual(demo.should_summarize({"messages": messages}), expected)

    def test_tool_call_is_not_a_completed_assistant_answer(self):
        messages = [
            HumanMessage(content="Look up Atlas."),
            AIMessage(
                content="",
                tool_calls=[{"name": "search", "args": {}, "id": "search-1"}],
            ),
            *[HumanMessage(content=f"Question {index}") for index in range(7)],
        ]
        self.assertEqual(demo.should_summarize({"messages": messages}), "chatbot")


if __name__ == "__main__":
    unittest.main()
