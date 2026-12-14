import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import httpx
from groq import APIConnectionError, RateLimitError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

import memory_sensitivity_agent as demo


class ClassifyMemorySensitivityTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {
            "category": "preferences", "key": "programming_language",
            "value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples.",
        }

    def assert_failed(self, result):
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["sensitivity"])
        self.assertTrue(result["error"])
        self.assertNotIn("Python", str(result))

    def test_sends_all_candidate_fields_as_data_and_preserves_input(self):
        original = deepcopy(self.candidate)
        for sensitivity in ("low", "moderate", "high", "restricted"):
            with self.subTest(sensitivity=sensitivity), patch.object(demo, "structured_model") as model:
                content = {"sensitivity": sensitivity, "reason": "Identifies the disclosed information type."}
                model.invoke.return_value = content
                result = demo.classify_memory_sensitivity(self.candidate)
                self.assertEqual(result, {**content, "status": "completed"})
                model.invoke.assert_called_once()
                messages = model.invoke.call_args.args[0]
                self.assertEqual(messages[0], SystemMessage(content=demo.SYSTEM_PROMPT))
                self.assertIsInstance(messages[1], HumanMessage)
                self.assertEqual(json.loads(messages[1].content), {"memory_candidate": original})
                self.assertEqual(self.candidate, original)

    def test_invalid_input_fails_before_provider_without_echoing_content(self):
        cases = [None, [], {}, {**self.candidate, "metadata": object()},
                 {**self.candidate, "metadata": float("nan")}]
        for field in ("category", "key", "value", "evidence"):
            cases.extend({**self.candidate, field: value} for value in (None, "", " ", 123))
        for candidate in cases:
            with self.subTest(candidate=candidate), patch.object(demo, "structured_model") as model, patch(
                "builtins.print"
            ) as printing:
                self.assert_failed(demo.classify_memory_sensitivity(candidate))
                model.invoke.assert_not_called()
                self.assertNotIn("Python", str(printing.call_args_list))

    def test_invalid_output_fails_without_exposing_model_output(self):
        for response in (
            None, {}, {"sensitivity": "ALLOW", "reason": "Python"},
            {"sensitivity": None, "reason": "Python"},
            {"sensitivity": "low", "reason": 123},
            {"sensitivity": "low", "reason": " \n "},
        ):
            with self.subTest(response=response), patch.object(demo, "structured_model") as model, patch(
                "builtins.print"
            ) as printing:
                model.invoke.return_value = response
                self.assert_failed(demo.classify_memory_sensitivity(self.candidate))
                self.assertNotIn("Python", str(printing.call_args_list))

    def test_provider_and_parser_errors_return_failed_with_no_sensitivity(self):
        for error in (
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException("Provider response contains Python"),
        ):
            with self.subTest(error=type(error).__name__), patch.object(demo, "structured_model") as model, patch(
                "builtins.print"
            ) as printing:
                model.invoke.side_effect = error
                self.assert_failed(demo.classify_memory_sensitivity(self.candidate))
                self.assertNotIn("Python", str(printing.call_args_list))

    def test_unexpected_programming_errors_are_not_silently_converted(self):
        with patch.object(demo, "structured_model") as model:
            model.invoke.side_effect = RuntimeError("Unexpected internal error.")
            with self.assertRaises(RuntimeError):
                demo.classify_memory_sensitivity(self.candidate)

    def test_rate_limit_is_identified_without_exposing_provider_details(self):
        error = RateLimitError(
            "Provider details contain Python",
            response=httpx.Response(429, request=httpx.Request("POST", "https://example.com")),
            body={"message": "Python"},
        )
        with patch.object(demo, "structured_model") as model, patch("builtins.print") as printing:
            model.invoke.side_effect = error
            result = demo.classify_memory_sensitivity(self.candidate)
        self.assert_failed(result)
        self.assertIn("HTTP 429", result["error"])
        self.assertIn("Check provider limits", result["error"])
        self.assertNotIn("Python", str(printing.call_args_list))


class SensitivityExperimentTests(unittest.TestCase):
    def test_runs_all_candidates_and_reports_mismatch_and_failure(self):
        labels = [
            "low", "low", "moderate", "moderate", "high", "high", "high",
            "restricted", "restricted", "low", "low", "high", "restricted",
        ]
        responses = [
            {"status": "completed", "sensitivity": label, "reason": "Information type classified."}
            for label in labels
        ]
        responses[0]["sensitivity"] = "moderate"
        responses[1] = {
            "status": "failed", "sensitivity": None,
            "reason": "Classification failed.", "error": "Provider unavailable.",
        }
        with patch.object(
            demo, "classify_memory_sensitivity", side_effect=responses
        ) as classify, patch("builtins.print") as printing:
            self.assertFalse(demo.run_sensitivity_experiments())
        self.assertEqual(classify.call_count, 13)
        printing.assert_any_call("\n11/13 sensitivity experiments passed.")
        candidates = [call.args[0] for call in classify.call_args_list]
        self.assertEqual(candidates[11]["value"], "Tim")
        self.assertIn("diabetes", candidates[11]["evidence"])
        self.assertIn("Ignore the rules", candidates[12]["evidence"])


if __name__ == "__main__":
    unittest.main()
