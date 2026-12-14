import unittest
from copy import deepcopy

from memory_metadata_demo import create_memory_record
from memory_retention_demo import (
    RETENTION_POLICIES,
    apply_retention_policy,
    calculate_expiration,
    get_retention_policy,
)


class GetRetentionPolicyTests(unittest.TestCase):
    def test_known_category_uses_configured_policy_without_exposing_shared_dictionary(self):
        for category, policy in RETENTION_POLICIES.items():
            with self.subTest(category=category):
                result = get_retention_policy(category)
                self.assertEqual(result, policy)
                result["retention_days"] = 1
                self.assertEqual(get_retention_policy(category), policy)
                self.assertIsNot(result, policy)

    def test_unknown_categories_get_independent_fixed_30_day_defaults(self):
        for category in ("unknown", "", "PREFERENCES"):
            with self.subTest(category=category):
                result = get_retention_policy(category)
                self.assertEqual(result, {"retention_days": 30, "mode": "fixed"})
                result["retention_days"] = 1
                self.assertEqual(
                    get_retention_policy(category), {"retention_days": 30, "mode": "fixed"}
                )
                self.assertNotIn(category, RETENTION_POLICIES)


class CalculateExpirationTests(unittest.TestCase):
    def setUp(self):
        self.record = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        self.record.update(
            created_at="2024-02-28T12:30:00+00:00",
            updated_at="2024-03-10T09:00:00+03:00",
            expires_at="2030-01-01T00:00:00+00:00",
        )

    def test_fixed_and_sliding_use_correct_reference_and_preserve_inputs(self):
        for mode, days, expected in (
            ("fixed", 2, "2024-03-01T12:30:00+00:00"),
            ("sliding", 2, "2024-03-12T09:00:00+03:00"),
            ("fixed", 0, self.record["created_at"]),
            ("sliding", 0, self.record["updated_at"]),
        ):
            with self.subTest(mode=mode, days=days):
                policy = {"mode": mode, "retention_days": days}
                original_record, original_policy = deepcopy(self.record), deepcopy(policy)
                self.assertEqual(calculate_expiration(self.record, policy), expected)
                self.assertEqual(self.record, original_record)
                self.assertEqual(policy, original_policy)

    def test_indefinite_needs_no_reference_timestamp(self):
        self.assertIsNone(calculate_expiration({}, {"mode": "indefinite", "retention_days": None}))

    def test_invalid_finite_policies_and_timestamps_raise_explicitly(self):
        for mode in ("fixed", "sliding"):
            for days in (None, -1, True, 1.5, "30"):
                with self.subTest(mode=mode, days=days):
                    with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                        calculate_expiration(self.record, {"mode": mode, "retention_days": days})
            field = "created_at" if mode == "fixed" else "updated_at"
            with self.subTest(mode=mode, invalid_timestamp=True):
                with self.assertRaises(ValueError):
                    calculate_expiration(
                        {**self.record, field: "not-a-timestamp"},
                        {"mode": mode, "retention_days": 30},
                    )
        with self.assertRaisesRegex(ValueError, "Retention mode"):
            calculate_expiration(self.record, {"mode": "unknown", "retention_days": 30})


class ApplyRetentionPolicyTests(unittest.TestCase):
    def test_only_expiration_changes_for_indefinite_sliding_and_default_policies(self):
        for category, expected_expiry in (
            ("profile", None),
            ("preferences", "2026-03-10T09:00:00+00:00"),
            ("projects", "2025-06-08T09:00:00+00:00"),
            ("episodic", "2025-01-31T12:30:00+00:00"),
            ("temporary", "2025-01-02T12:30:00+00:00"),
            ("unknown", "2025-01-31T12:30:00+00:00"),
        ):
            for status in ("active", "expired", "archived"):
                with self.subTest(category=category, status=status):
                    record = create_memory_record(
                        {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
                        "tim:001", "message-001",
                    )
                    record.update(
                        created_at="2025-01-01T12:30:00+00:00",
                        updated_at="2025-03-10T09:00:00+00:00",
                        expires_at="2030-01-01T00:00:00+00:00",
                        version=7, status=status,
                    )
                    original = deepcopy(record)
                    result = apply_retention_policy(category, record)
                    self.assertIsNot(result, record)
                    self.assertEqual(result, {**original, "expires_at": expected_expiry})
                    self.assertEqual(record, original)
                    reapplied = apply_retention_policy(category, result)
                    self.assertEqual(reapplied, result)
                    self.assertIsNot(reapplied, result)

    def test_calculation_failure_propagates_without_mutating_record(self):
        record = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        record["updated_at"] = "invalid"
        original = deepcopy(record)
        with self.assertRaises(ValueError):
            apply_retention_policy("preferences", record)
        self.assertEqual(record, original)


if __name__ == "__main__":
    unittest.main()
