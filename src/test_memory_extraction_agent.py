import unittest
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

import memory_extraction_agent as demo


class ExtractMemoriesTests(unittest.TestCase):
    def setUp(self):
        self.message = "I prefer Python for my projects."
        self.candidate: demo.MemoryCandidate = {
            "category": "preferences",
            "key": "programming_language",
            "value": "Python",
            "evidence": self.message,
            "reason": "Useful when tailoring project code examples.",
        }

    def test_sends_separate_instructions_and_user_data_and_returns_candidates(self):
        with patch.object(demo, "extraction_model") as model:
            model.invoke.return_value = {"memories": [self.candidate]}
            result = demo.extract_memories(self.message)
        model.invoke.assert_called_once_with([
            SystemMessage(content=demo.SYSTEM_PROMPT),
            HumanMessage(content=self.message),
        ])
        self.assertEqual(result, {"memories": [self.candidate], "status": "completed"})

    def test_empty_model_result_is_a_successful_no_memory_result(self):
        message = "Can you show me a Python example?"
        with patch.object(demo, "extraction_model") as model:
            model.invoke.return_value = {"memories": []}
            result = demo.extract_memories(message)
        self.assertEqual(result, {"memories": [], "status": "completed"})
        self.assertEqual(model.invoke.call_args.args[0][1].content, message)

    def test_blank_input_does_not_invoke_provider(self):
        with patch.object(demo, "extraction_model") as model:
            self.assertEqual(
                demo.extract_memories(" \n "),
                {"memories": [], "status": "completed"},
            )
        model.invoke.assert_not_called()

    def test_rejects_malformed_candidates_without_leaking_output_into_errors(self):
        for update in (
            {"category": "unsupported"},
            {"key": "Programming Language"},
            {"key": "database__preference"},
            {"value": 123},
            {"value": "  "},
            {"evidence": "I love Python"},
            {"evidence": ""},
            {"reason": " "},
        ):
            with self.subTest(update=update):
                with (
                    patch.object(demo, "extraction_model") as model,
                    patch("builtins.print") as print_message,
                ):
                    model.invoke.return_value = {"memories": [{**self.candidate, **update}]}
                    result = demo.extract_memories(self.message)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["memories"], [])
                self.assertIn("error", result)
                print_message.assert_called_once()
                self.assertNotIn(self.message, result["error"])

    def test_evidence_is_case_sensitive_and_must_be_contiguous(self):
        for evidence in ("i prefer Python", "I prefer ... projects.", "Python for"):
            with self.subTest(evidence=evidence):
                with (
                    patch.object(demo, "extraction_model") as model,
                    patch("builtins.print"),
                ):
                    model.invoke.return_value = {
                        "memories": [{**self.candidate, "evidence": evidence}]
                    }
                    result = demo.extract_memories(self.message)
                self.assertEqual(
                    result["status"],
                    "completed" if evidence == "Python for" else "failed",
                )

    def test_duplicate_keys_fail_without_returning_a_partial_result(self):
        with patch.object(demo, "extraction_model") as model, patch("builtins.print"):
            model.invoke.return_value = {"memories": [self.candidate, self.candidate]}
            result = demo.extract_memories(self.message)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["memories"], [])
        self.assertIn("Duplicate", result["error"])

    def test_extraction_rejects_credentials_via_separate_validator(self):
        message = "My API key is example-placeholder."
        candidate = {
            **self.candidate,
            "key": "api_key",
            "value": "example-placeholder",
            "evidence": message,
        }
        with (
            patch.object(demo, "extraction_model") as model,
            patch.object(demo, "validate_memory_candidate", wraps=demo.validate_memory_candidate) as validate,
            patch("builtins.print") as print_message,
        ):
            model.invoke.return_value = {"memories": [candidate]}
            result = demo.extract_memories(message)
        validate.assert_called_once_with(candidate, message)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["memories"], [])
        self.assertNotIn("example-placeholder", str(print_message.call_args_list))

    def test_provider_and_parser_failures_are_explicit_and_do_not_echo_input(self):
        for error in (
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException(self.message),
        ):
            with self.subTest(error=type(error).__name__):
                with patch.object(demo, "extraction_model") as model, patch("builtins.print"):
                    model.invoke.side_effect = error
                    result = demo.extract_memories(self.message)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["memories"], [])
                self.assertNotIn(self.message, result["error"])


class ValidateMemoryCandidateTests(unittest.TestCase):
    def setUp(self):
        self.message = "I prefer Python for my projects."
        self.candidate = {
            "category": "preferences",
            "key": "programming_language",
            "value": "Python",
            "evidence": self.message,
            "reason": "Useful for future code examples.",
        }

    def test_validates_without_calling_model_or_mutating_candidate(self):
        original = self.candidate.copy()
        with patch.object(demo, "extraction_model") as model:
            self.assertTrue(demo.validate_memory_candidate(self.candidate, self.message))
        model.invoke.assert_not_called()
        self.assertEqual(self.candidate, original)

    def test_rejects_unsupported_categories_malformed_keys_and_blank_fields(self):
        for update in (
            {"category": "unknown"}, {"key": "PythonPreference"}, {"key": "_language"},
            {"key": "language__preference"}, {"key": "language\n"},
            {"value": ""}, {"value": " \n"}, {"evidence": " "}, {"reason": ""},
            {"value": None}, {"evidence": "i prefer Python"},
            {"evidence": "I prefer ... projects."},
        ):
            with self.subTest(update=update), patch("builtins.print") as printing:
                self.assertFalse(demo.validate_memory_candidate(
                    {**self.candidate, **update}, self.message
                ))
                printing.assert_called_once()

    def test_length_limits_accept_exact_boundary_and_reject_one_over(self):
        for field, limit in (("key", 64), ("value", 1000)):
            for length, expected in ((limit, True), (limit + 1, False)):
                with self.subTest(field=field, length=length), patch("builtins.print"):
                    self.assertEqual(
                        demo.validate_memory_candidate(
                            {**self.candidate, field: "a" * length}, self.message
                        ),
                        expected,
                    )

    def test_rejects_obvious_credential_keys_without_echoing_values(self):
        for key in (
            "password", "database_password", "api_key", "groq_api_key", "apikey",
            "access_token", "refresh_token", "private_key", "client_secret",
            "recovery_codes", "credentials",
        ):
            with self.subTest(key=key), patch("builtins.print") as printing:
                self.assertFalse(demo.validate_memory_candidate(
                    {**self.candidate, "key": key}, self.message
                ))
                self.assertNotIn(self.message, str(printing.call_args_list))

    def test_rejects_secret_patterns_hidden_in_any_text_field(self):
        for secret in (
            "sk-" + "x" * 24,
            "gsk_" + "x" * 24,
            "ghp_" + "x" * 24,
            "-----BEGIN PRIVATE KEY-----",
            "Bearer example-placeholder",
            "eyJexample.payload.signature",
            "password: example-placeholder",
            "API key is example-placeholder",
        ):
            for field in ("value", "evidence", "reason"):
                with self.subTest(secret=secret, field=field), patch("builtins.print") as printing:
                    candidate = {**self.candidate, field: secret}
                    message = secret if field == "evidence" else self.message
                    self.assertFalse(demo.validate_memory_candidate(candidate, message))
                    self.assertNotIn(secret, str(printing.call_args_list))

    def test_security_related_work_is_not_automatically_a_secret(self):
        message = "I am building a password manager."
        candidate = {
            **self.candidate,
            "category": "projects",
            "key": "current_project",
            "value": "Password manager",
            "evidence": message,
        }
        self.assertTrue(demo.validate_memory_candidate(candidate, message))


if __name__ == "__main__":
    unittest.main()
