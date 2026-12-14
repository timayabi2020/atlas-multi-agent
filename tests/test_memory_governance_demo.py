import unittest

from memory_governance_demo import evaluate_memory_governance


class EvaluateMemoryGovernanceTests(unittest.TestCase):
    def test_ordered_rules_and_consent_requirements(self):
        cases = [
            ("restricted", "denied", False, "DENY", "disabled"),
            ("high", "unknown", False, "DENY", "disabled"),
            ("restricted", "explicit", True, "DENY", "Restricted"),
            ("restricted", "denied", True, "DENY", "Restricted"),
            ("restricted", "unknown", True, "DENY", "Restricted"),
            ("high", "denied", True, "DENY", "denied consent"),
            ("low", "denied", True, "DENY", "denied consent"),
            ("high", "unknown", True, "REQUIRE_CONSENT", "unknown"),
            ("low", "unknown", True, "REQUIRE_CONSENT", "unknown"),
            ("high", "implicit", True, "REQUIRE_CONSENT", "explicit consent"),
            ("high", "explicit", True, "ALLOW", "satisfied"),
            ("moderate", "implicit", True, "ALLOW", "satisfied"),
            ("moderate", "explicit", True, "ALLOW", "satisfied"),
            ("low", "implicit", True, "ALLOW", "satisfied"),
            ("low", "explicit", True, "ALLOW", "satisfied"),
        ]
        for sensitivity, consent, enabled, decision, explanation in cases:
            with self.subTest(sensitivity=sensitivity, consent=consent, enabled=enabled):
                result = evaluate_memory_governance(sensitivity, consent, enabled)
                self.assertEqual(result["sensitivity"], sensitivity)
                self.assertEqual(result["consent"], consent)
                self.assertEqual(result["decision"], decision)
                self.assertIn(explanation, result["reason"])

    def test_enabled_by_default_and_invalid_inputs_do_not_fall_through_to_allow(self):
        self.assertEqual(evaluate_memory_governance("low", "implicit")["decision"], "ALLOW")
        for sensitivity, consent, enabled in (
            ("invalid", "explicit", True),
            ("low", "invalid", True),
            ("low", "explicit", "false"),
            ("low", "explicit", 1),
        ):
            with self.subTest(sensitivity=sensitivity, consent=consent, enabled=enabled):
                with self.assertRaises(ValueError):
                    evaluate_memory_governance(sensitivity, consent, enabled)


if __name__ == "__main__":
    unittest.main()
