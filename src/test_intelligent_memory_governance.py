import unittest
from copy import deepcopy
from unittest.mock import Mock, call, patch

import intelligent_memory_governance as demo


class GovernMemoryCandidateTests(unittest.TestCase):
    def setUp(self):
        self.candidate = {
            "category": "preferences", "key": "programming_language",
            "value": "Python", "evidence": "I prefer Python.",
        }
        self.message = "I prefer Python."

    def test_classifies_candidate_and_delegates_to_governance_without_mutation(self):
        original = deepcopy(self.candidate)
        cases = [
            ("low", "implicit", "ALLOW"),
            ("moderate", "explicit", "ALLOW"),
            ("high", "implicit", "REQUIRE_CONSENT"),
            ("high", "explicit", "ALLOW"),
            ("low", "denied", "DENY"),
            ("low", "unknown", "REQUIRE_CONSENT"),
        ]
        for sensitivity, consent, expected in cases:
            with self.subTest(sensitivity=sensitivity, consent=consent), patch.object(
                demo, "classify_memory_sensitivity",
                return_value={"status": "completed", "sensitivity": sensitivity, "reason": "Sensitive content."},
            ) as classify_sensitivity, patch.object(
                demo, "classify_memory_consent",
                return_value={"status": "completed", "consent": consent, "reason": "Consent signal."},
            ) as classify_consent, patch.object(
                demo, "evaluate_memory_governance", wraps=demo.evaluate_memory_governance
            ) as evaluate:
                execution = Mock()
                execution.attach_mock(classify_sensitivity, "sensitivity")
                execution.attach_mock(classify_consent, "consent")
                execution.attach_mock(evaluate, "evaluate")
                result = demo.govern_memory_candidate(self.candidate, self.message)
                self.assertEqual(result["status"], "completed")
                self.assertEqual(result["decision"], expected)
                self.assertEqual(result["sensitivity"], sensitivity)
                self.assertEqual(result["consent"], consent)
                self.assertTrue(result["reason"])
                self.assertNotIn("error", result)
                classify_sensitivity.assert_called_once_with(self.candidate)
                classify_consent.assert_called_once_with(self.candidate, self.message)
                evaluate.assert_called_once_with(sensitivity, consent, True)
                self.assertEqual(execution.mock_calls, [
                    call.sensitivity(self.candidate),
                    call.consent(self.candidate, self.message),
                    call.evaluate(sensitivity, consent, True),
                ])
                self.assertEqual(self.candidate, original)

    def test_invalid_inputs_and_evidence_fail_before_disabled_check_or_classifiers(self):
        candidates = [None, [], {}, {**self.candidate, "metadata": object()},
                      {**self.candidate, "metadata": float("nan")}]
        for field in ("category", "key", "value", "evidence"):
            candidates.extend({**self.candidate, field: value} for value in (None, "", " ", 123))
        candidates.extend(
            {**self.candidate, "evidence": evidence}
            for evidence in ("I prefer Rust.", "i prefer python.")
        )
        cases = [(candidate, self.message) for candidate in candidates]
        cases.extend((self.candidate, message) for message in (None, "", " \n ", 123))
        for candidate, message in cases:
            for enabled in (True, False):
                with self.subTest(candidate=candidate, message=message, enabled=enabled), patch.object(
                    demo, "classify_memory_sensitivity"
                ) as sensitivity, patch.object(demo, "classify_memory_consent") as consent, patch.object(
                    demo, "evaluate_memory_governance"
                ) as evaluate, patch("builtins.print") as printing:
                    result = demo.govern_memory_candidate(candidate, message, memory_enabled=enabled)
                    self.assertEqual(result["status"], "failed")
                    self.assertEqual(result["decision"], "DENY")
                    self.assertIsNone(result["sensitivity"])
                    self.assertIsNone(result["consent"])
                    self.assertTrue(result["error"])
                    self.assertNotIn("Python", str(result))
                    self.assertNotIn("Python", str(printing.call_args_list))
                    sensitivity.assert_not_called()
                    consent.assert_not_called()
                    evaluate.assert_not_called()

    def test_verbatim_excerpt_is_valid_without_requiring_full_message_equality(self):
        with patch.object(demo, "classify_memory_sensitivity") as sensitivity:
            result = demo.govern_memory_candidate(
                self.candidate, "For context: I prefer Python. Please remember this.", memory_enabled=False,
            )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["reason"], "Memory is disabled.")
        sensitivity.assert_not_called()

    def test_disabled_memory_denies_without_classifiers_or_policy_evaluation(self):
        with patch.object(demo, "classify_memory_sensitivity") as sensitivity, patch.object(
            demo, "classify_memory_consent"
        ) as consent, patch.object(demo, "evaluate_memory_governance") as evaluate:
            result = demo.govern_memory_candidate(self.candidate, self.message, memory_enabled=False)
        self.assertEqual(result, {
            "status": "completed", "sensitivity": None, "consent": None,
            "decision": "DENY", "reason": "Memory is disabled.",
        })
        sensitivity.assert_not_called()
        consent.assert_not_called()
        evaluate.assert_not_called()

    def test_sensitivity_failure_or_missing_label_denies_and_stops(self):
        for status, label in (("failed", None), ("failed", "low"), ("completed", None), ("completed", "invalid")):
            with self.subTest(status=status, label=label), patch.object(
                demo, "classify_memory_sensitivity",
                return_value={"status": status, "sensitivity": label, "reason": "Python", "error": "Python"},
            ), patch.object(demo, "classify_memory_consent") as consent, patch.object(
                demo, "evaluate_memory_governance"
            ) as evaluate, patch("builtins.print") as printing:
                result = demo.govern_memory_candidate(self.candidate, self.message)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["decision"], "DENY")
                self.assertIsNone(result["sensitivity"])
                self.assertIsNone(result["consent"])
                self.assertTrue(result["error"])
                self.assertNotIn("Python", str(result))
                self.assertNotIn("Python", str(printing.call_args_list))
                consent.assert_not_called()
                evaluate.assert_not_called()

    def test_restricted_information_denies_before_consent_or_policy_evaluation(self):
        with patch.object(
            demo, "classify_memory_sensitivity",
            return_value={"status": "completed", "sensitivity": "restricted", "reason": "Credential."},
        ) as sensitivity, patch.object(demo, "classify_memory_consent") as consent, patch.object(
            demo, "evaluate_memory_governance"
        ) as evaluate:
            result = demo.govern_memory_candidate(self.candidate, self.message)
        self.assertEqual(result, {
            "status": "completed", "sensitivity": "restricted", "consent": None,
            "decision": "DENY",
            "reason": "Restricted information cannot be stored, regardless of consent.",
        })
        sensitivity.assert_called_once_with(self.candidate)
        consent.assert_not_called()
        evaluate.assert_not_called()

    def test_consent_failure_or_missing_label_preserves_sensitivity_and_denies(self):
        for status, label in (("failed", None), ("failed", "explicit"), ("completed", None), ("completed", "invalid")):
            with self.subTest(status=status, label=label), patch.object(
                demo, "classify_memory_sensitivity",
                return_value={"status": "completed", "sensitivity": "high", "reason": "Information type."},
            ), patch.object(
                demo, "classify_memory_consent",
                return_value={"status": status, "consent": label, "reason": "Python", "error": "Python"},
            ), patch.object(demo, "evaluate_memory_governance") as evaluate, patch("builtins.print") as printing:
                result = demo.govern_memory_candidate(self.candidate, self.message)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["decision"], "DENY")
                self.assertEqual(result["sensitivity"], "high")
                self.assertIsNone(result["consent"])
                self.assertTrue(result["error"])
                self.assertNotIn("Python", str(result))
                self.assertNotIn("Python", str(printing.call_args_list))
                evaluate.assert_not_called()

    def test_invalid_enabled_flag_fails_before_classification(self):
        for enabled in (None, 0, 1, "false"):
            with self.subTest(enabled=enabled), patch.object(
                demo, "classify_memory_sensitivity"
            ) as sensitivity, patch.object(demo, "classify_memory_consent") as consent, patch(
                "builtins.print"
            ):
                result = demo.govern_memory_candidate(self.candidate, self.message, memory_enabled=enabled)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["decision"], "DENY")
                self.assertEqual(result["error"], "memory_enabled must be a boolean.")
                sensitivity.assert_not_called()
                consent.assert_not_called()

    def test_unexpected_classifier_error_propagates(self):
        with patch.object(demo, "classify_memory_sensitivity", side_effect=RuntimeError("Unexpected error")):
            with self.assertRaises(RuntimeError):
                demo.govern_memory_candidate(self.candidate, self.message)


class GovernanceExperimentTests(unittest.TestCase):
    def test_runs_real_gate_with_independent_candidates_and_controlled_failures(self):
        sensitivities = [
            {"status": "completed", "sensitivity": label, "reason": "Information type."}
            for label in ("low", "low", "high", "high", "restricted", "low", "low")
        ]
        consents = [
            {"status": "completed", "consent": label, "reason": "Consent signal."}
            for label in ("implicit", "explicit", "implicit", "explicit", "denied", "unknown")
        ]
        with patch.object(
            demo, "classify_memory_sensitivity", side_effect=sensitivities
        ) as sensitivity, patch.object(
            demo, "classify_memory_consent", side_effect=consents
        ) as consent, patch.object(
            demo, "govern_memory_candidate", wraps=demo.govern_memory_candidate
        ) as govern, patch("builtins.print") as printing:
            self.assertTrue(demo.run_governance_experiments())
        self.assertEqual(govern.call_count, 11)
        self.assertEqual(sensitivity.call_count, 7)
        self.assertEqual(consent.call_count, 6)
        candidates = [invocation.args[0] for invocation in govern.call_args_list]
        self.assertEqual(len({id(candidate) for candidate in candidates}), 11)
        for invocation in govern.call_args_list[:10]:
            self.assertIn(invocation.args[0]["evidence"], invocation.args[1])
        self.assertNotIn(candidates[10]["evidence"], govern.call_args_list[10].args[1])
        self.assertFalse(govern.call_args_list[7].kwargs["memory_enabled"])
        printing.assert_any_call("\n11/11 governance experiments passed.")

    def test_continues_and_rejects_wrong_decision_or_status(self):
        decisions = [
            "ALLOW", "ALLOW", "REQUIRE_CONSENT", "ALLOW", "DENY", "DENY",
            "REQUIRE_CONSENT", "DENY", "DENY", "DENY", "DENY",
        ]
        responses = [
            {
                "status": "completed" if index < 8 else "failed",
                "sensitivity": None, "consent": None, "decision": decision,
                "reason": "Governance outcome.",
                **({"error": "Controlled failure."} if index >= 8 else {}),
            }
            for index, decision in enumerate(decisions)
        ]
        responses[0]["decision"] = "DENY"
        responses[8] = {
            "status": "completed", "sensitivity": None, "consent": None,
            "decision": "DENY", "reason": "Wrong success status for a failure.",
        }
        with patch.object(
            demo, "govern_memory_candidate", side_effect=responses
        ) as govern, patch("builtins.print") as printing:
            self.assertFalse(demo.run_governance_experiments())
        self.assertEqual(govern.call_count, 11)
        printing.assert_any_call("\n9/11 governance experiments passed.")


if __name__ == "__main__":
    unittest.main()
