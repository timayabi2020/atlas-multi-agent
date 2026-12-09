import unittest
from copy import deepcopy
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import conversation_summary_demo as demo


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
