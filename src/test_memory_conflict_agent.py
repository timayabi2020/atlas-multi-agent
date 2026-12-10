import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

import memory_conflict_agent as demo


class ClassifyConflictTests(unittest.TestCase):
    def setUp(self):
        self.existing = {"value": "SQLite", "evidence": "I prefer SQLite."}
        self.incoming = {"value": "PostgreSQL"}
        self.message = "Correction: I prefer PostgreSQL, not SQLite."
        self.content: demo.ConflictContent = {
            "classification": "explicit_correction",
            "reason": "The user explicitly replaces the previous preference.",
            "evidence": self.message,
        }

    def test_sends_memories_and_user_message_and_does_not_mutate_inputs(self):
        original = deepcopy((self.existing, self.incoming))
        with patch.object(demo, "conflict_model") as model:
            model.invoke.return_value = self.content
            result = demo.classify_conflict(self.existing, self.incoming, self.message)
        self.assertEqual(result, {**self.content, "status": "completed"})
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        self.assertEqual(messages[0], SystemMessage(content=demo.SYSTEM_PROMPT))
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(json.loads(messages[1].content), {
            "existing_memory": self.existing,
            "incoming_memory": self.incoming,
            "user_message": self.message,
        })
        self.assertEqual((self.existing, self.incoming), original)

    def test_rejects_invalid_output_without_echoing_model_content(self):
        for update in (
            {"classification": "UPDATE"}, {"reason": " "}, {"reason": 123},
            {"evidence": ""}, {"evidence": "I prefer SQLite."},
            {"evidence": self.message.lower()},
        ):
            with self.subTest(update=update):
                with patch.object(demo, "conflict_model") as model, patch("builtins.print") as printing:
                    model.invoke.return_value = {**self.content, **update}
                    result = demo.classify_conflict(self.existing, self.incoming, self.message)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["classification"], "ambiguous")
                self.assertEqual(result["evidence"], "")
                self.assertIn("error", result)
                self.assertNotIn(self.message, str(printing.call_args_list))

    def test_rejects_invalid_input_before_calling_provider(self):
        for existing, incoming, message in (
            (self.existing, self.incoming, " "),
            ({}, self.incoming, self.message),
            (self.existing, {"value": 123}, self.message),
            ({"value": " "}, self.incoming, self.message),
            (self.existing, {"value": "PostgreSQL", "metadata": object()}, self.message),
        ):
            with self.subTest(existing=existing, incoming=incoming):
                with patch.object(demo, "conflict_model") as model, patch("builtins.print"):
                    result = demo.classify_conflict(existing, incoming, message)
                self.assertEqual(result["status"], "failed")
                model.invoke.assert_not_called()

    def test_provider_and_parser_errors_return_explicit_failures(self):
        for error in (
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException("Invalid provider output"),
        ):
            with self.subTest(error=type(error).__name__):
                with patch.object(demo, "conflict_model") as model, patch("builtins.print"):
                    model.invoke.side_effect = error
                    result = demo.classify_conflict(self.existing, self.incoming, self.message)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["classification"], "ambiguous")


class ConflictExperimentRunnerTests(unittest.TestCase):
    def test_runs_all_experiments_and_reports_a_mismatch_and_provider_failure(self):
        responses = [
            {"classification": classification, "reason": "Test reason.", "evidence": message}
            for classification, message in (
                ("explicit_correction", "Actually, my preferred language is Java."),
                ("confirmed_change", "I now prefer Java instead of Python."),
                ("semantic_equivalence", "python is my preferred language."),
                ("tentative_change", "I might switch to Java."),
                ("ambiguous", "My colleague prefers Java."),
            )
        ]
        responses.append(OutputParserException("Invalid output"))
        with patch.object(demo, "conflict_model") as model, patch("builtins.print") as printing:
            model.invoke.side_effect = responses
            success = demo.run_conflict_experiments()
        self.assertFalse(success)
        self.assertEqual(model.invoke.call_count, 6)
        printing.assert_any_call("\n4/6 experiments passed.")
        payloads = [json.loads(call.args[0][1].content) for call in model.invoke.call_args_list]
        self.assertEqual(payloads[2]["incoming_memory"]["value"], "python")
        self.assertTrue(all(payload["existing_memory"]["value"] == "Python" for payload in payloads))


if __name__ == "__main__":
    unittest.main()
