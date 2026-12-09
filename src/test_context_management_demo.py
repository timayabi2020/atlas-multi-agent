import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately

import context_management_demo as demo
from context_management_demo import (
    calculate_context_metrics,
    select_context,
    select_sliding_window,
)


class SelectContextTests(unittest.TestCase):
    def test_oversized_latest_human_message_is_rejected_before_trimming(self):
        question = HumanMessage(content="x" * 1000, id="latest-question")
        messages = [
            HumanMessage(content="Earlier question"),
            question,
            AIMessage(content="A later reply"),
        ]
        original = deepcopy(messages)
        required = count_tokens_approximately([question])
        budget = required - 1
        with patch("context_management_demo.trim_messages") as trim:
            with self.assertRaisesRegex(
                ValueError,
                f"Latest human message requires approximately {required} tokens, "
                f"exceeding the {budget}-token context budget",
            ):
                select_context(messages, max_tokens=budget)
        trim.assert_not_called()
        self.assertEqual(messages, original)

    def test_latest_question_is_allowed_at_exact_budget(self):
        question = HumanMessage(content="What is my name?", id="question")
        budget = count_tokens_approximately([question])
        self.assertEqual(select_context([question], max_tokens=budget), [question])

    def test_oversized_older_question_does_not_prevent_selecting_latest_question(self):
        latest = HumanMessage(content="Latest question", id="latest")
        messages = [
            HumanMessage(content="x" * 1000, id="older"),
            AIMessage(content="Earlier reply"),
            latest,
        ]
        original = deepcopy(messages)
        budget = count_tokens_approximately([latest])
        selected = select_context(messages, max_tokens=budget)
        self.assertEqual(selected, [latest])
        self.assertLessEqual(count_tokens_approximately(selected), budget)
        self.assertEqual(messages, original)

    def test_empty_history_needs_no_human_message_check(self):
        self.assertEqual(select_context([], max_tokens=100), [])
        self.assertEqual(select_sliding_window([], max_messages=5), [])

    def test_invalid_budgets_are_rejected_even_for_empty_history(self):
        for budget in (0, -1, True, 1.5, "10"):
            for selector in (select_context, select_sliding_window):
                with self.subTest(budget=budget, selector=selector.__name__):
                    with self.assertRaisesRegex(ValueError, "must be a positive integer"):
                        selector([], budget)

    def test_latest_question_is_explicitly_rejected_if_later_messages_displace_it(self):
        question = HumanMessage(content="Latest question")
        messages = [question, AIMessage(content="Long response " * 100)]
        for selector, budget in (
            (select_context, count_tokens_approximately([question])),
            (select_sliding_window, 1),
        ):
            with self.subTest(selector=selector.__name__):
                with self.assertRaisesRegex(ValueError, "drop the latest human message"):
                    selector(messages, budget)

    def test_both_strategies_select_recent_whole_messages_starting_with_human(self):
        messages = [
            HumanMessage(content="Older question"),
            AIMessage(content="Older answer"),
            HumanMessage(content="Recent question"),
            AIMessage(content="Recent answer"),
            HumanMessage(content="Latest question"),
        ]
        original = deepcopy(messages)
        expected = messages[2:]
        for selected in (
            select_sliding_window(messages, 4),
            select_context(messages, count_tokens_approximately(messages[1:])),
        ):
            self.assertEqual(selected, expected)
            self.assertIsInstance(selected[0], HumanMessage)
            self.assertIs(selected[-1], messages[-1])
            self.assertTrue(all(any(message is item for item in messages) for message in selected))
        self.assertEqual(messages, original)

    def test_metrics_match_estimated_counts_and_handle_empty_history(self):
        messages = [
            HumanMessage(content="Earlier question " * 10),
            AIMessage(content="Earlier answer"),
            HumanMessage(content="Latest question"),
        ]
        selected = select_sliding_window(messages, 1)
        metrics = calculate_context_metrics(messages, selected)
        original_tokens = count_tokens_approximately(messages)
        selected_tokens = count_tokens_approximately(selected)
        self.assertEqual(metrics, {
            "original_tokens": original_tokens,
            "selected_tokens": selected_tokens,
            "tokens_saved": original_tokens - selected_tokens,
            "original_message_count": 3,
            "selected_message_count": 1,
            "reduction_percentage": (original_tokens - selected_tokens) / original_tokens * 100,
        })
        self.assertEqual(calculate_context_metrics([], [])["reduction_percentage"], 0)

    def test_full_sqlite_history_survives_model_context_trimming(self):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(demo, "DB_PATH", str(Path(directory) / "conversations.db")),
                patch.object(demo, "model") as model,
                patch.object(
                    demo,
                    "select_context",
                    side_effect=lambda messages, max_tokens: select_context(messages, 30),
                ),
            ):
                model.invoke.side_effect = [
                    AIMessage(content="An earlier reply. " * 100),
                    AIMessage(content="I do not have enough information."),
                ]
                demo.send_message("thread-a", "My name is Tim. I am building Atlas.")
                original_history = deepcopy(demo.get_conversation_history("thread-a"))
                question = "What is my name?"
                demo.send_message("thread-a", question)

                self.assertEqual(
                    [message.content for message in model.invoke.call_args.args[0]],
                    [demo.SYSTEM_PROMPT, question],
                )
                saved_history = demo.get_conversation_history("thread-a")
                self.assertEqual(saved_history[:2], original_history)
                self.assertEqual(len(saved_history), 4)
                self.assertEqual(
                    [message.type for message in saved_history],
                    ["human", "ai", "human", "ai"],
                )
                self.assertEqual(saved_history[2].content, question)

    def test_comparison_demo_assertions_pass_without_calling_model(self):
        with patch.object(demo, "model") as model, patch("builtins.print") as print_message:
            demo.run_context_demo()
        model.invoke.assert_not_called()
        print_message.assert_any_call("\nSliding window:")


if __name__ == "__main__":
    unittest.main()
