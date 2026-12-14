import unittest
from copy import deepcopy
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import intelligent_memory_persistence as demo


class PersistMemoryTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryStore()
        self.message = "I prefer Python."
        self.incoming = {
            "category": "preferences",
            "key": "preferred_language",
            "value": "Python",
            "evidence": self.message,
            "reason": "Useful for future examples.",
        }
        self.namespace = ("tim", "preferences")
        self.key = "programming_language"

    def test_create_canonicalizes_key_and_preserves_input_without_calling_classifier(self):
        original = deepcopy(self.incoming)
        with patch.object(demo, "classify_conflict") as classify, patch("builtins.print"):
            result = demo.persist_memory("tim", self.incoming, self.message, self.store)
        self.assertEqual(result["operation"], "CREATE")
        self.assertEqual(result["category"], "preferences")
        self.assertEqual(result["key"], self.key)
        self.assertEqual(self.incoming, original)
        classify.assert_not_called()
        saved = self.store.get(self.namespace, self.key)
        assert saved is not None
        self.assertEqual(saved.value, {
            "value": "Python",
            "evidence": self.message,
            "reason": "Useful for future examples.",
            "source": "automatic_extraction",
        })
        self.assertIsNone(self.store.get(self.namespace, "preferred_language"))

    def test_same_value_with_new_metadata_preserves_existing_record(self):
        existing = {"value": "Python", "evidence": "Python is my favourite language."}
        self.store.put(self.namespace, self.key, existing)
        with (
            patch.object(demo, "classify_conflict") as classify,
            patch.object(InMemoryStore, "put") as put,
            patch("builtins.print"),
        ):
            result = demo.persist_memory("tim", self.incoming, self.message, self.store)
        self.assertEqual(result["operation"], "NO_OP")
        classify.assert_not_called()
        put.assert_not_called()
        saved = self.store.get(self.namespace, self.key)
        assert saved is not None
        self.assertEqual(saved.value, existing)

    def test_conflict_classification_controls_write_and_does_not_affect_other_users(self):
        for label, expected in (
            ("explicit_correction", "UPDATE"),
            ("confirmed_change", "UPDATE"),
            ("semantic_equivalence", "NO_OP"),
            ("tentative_change", "CONFLICT"),
            ("unrelated_information", "CONFLICT"),
            ("ambiguous", "CONFLICT"),
        ):
            with self.subTest(classification=label):
                existing = {"value": "Java", "evidence": "I prefer Java."}
                self.store.put(self.namespace, self.key, existing)
                self.store.put(("alex", "preferences"), self.key, {"value": "Rust"})
                classification = {
                    "classification": label,
                    "reason": "Classification explanation.",
                    "evidence": self.message,
                    "status": "completed",
                }
                with (
                    patch.object(demo, "classify_conflict", return_value=classification) as classify,
                    patch("builtins.print"),
                ):
                    result = demo.persist_memory("tim", self.incoming, self.message, self.store)
                classify.assert_called_once_with(existing, self.incoming, self.message)
                self.assertEqual(result["operation"], expected)
                self.assertEqual(result["reason"], classification["reason"])
                saved = self.store.get(self.namespace, self.key)
                alex = self.store.get(("alex", "preferences"), self.key)
                assert saved is not None and alex is not None
                self.assertEqual(saved.value["value"], "Python" if expected == "UPDATE" else "Java")
                if expected != "UPDATE":
                    self.assertEqual(saved.value, existing)
                self.assertEqual(alex.value, {"value": "Rust"})

    def test_classifier_failure_preserves_existing_record_and_returns_unresolved_conflict(self):
        existing = {"value": "Java"}
        self.store.put(self.namespace, self.key, existing)
        with (
            patch.object(demo, "classify_conflict", return_value={
                "classification": "ambiguous",
                "reason": "Classification unavailable.",
                "evidence": "",
                "status": "failed",
                "error": "Provider unavailable.",
            }),
            patch.object(InMemoryStore, "put") as put,
            patch("builtins.print"),
        ):
            result = demo.persist_memory("tim", self.incoming, self.message, self.store)
        self.assertEqual(result["operation"], "CONFLICT")
        self.assertIn("Provider unavailable.", result["reason"])
        put.assert_not_called()
        saved = self.store.get(self.namespace, self.key)
        assert saved is not None
        self.assertEqual(saved.value, existing)

    def test_store_failure_propagates_instead_of_reporting_create_success(self):
        with (
            patch.object(InMemoryStore, "put", side_effect=RuntimeError("Store unavailable")),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                demo.persist_memory("tim", self.incoming, self.message, self.store)
        self.assertIsNone(self.store.get(self.namespace, self.key))

    def test_invalid_identifiers_and_values_are_rejected_before_store_access(self):
        for user_id, updates in (
            ("", {}), ("tim", {"category": ""}), ("tim", {"key": " "}),
            ("tim", {"value": ""}), ("tim", {"value": 123}),
        ):
            with self.subTest(user_id=user_id, updates=updates):
                with patch.object(InMemoryStore, "get") as get:
                    with self.assertRaises(ValueError):
                        demo.persist_memory(
                            user_id, {**self.incoming, **updates}, self.message, self.store
                        )
                get.assert_not_called()


class PersistenceExperimentTests(unittest.TestCase):
    def test_sequential_experiments_check_values_and_reuse_one_canonical_record(self):
        classifications = [
            "tentative_change", "confirmed_change", "unrelated_information",
            "explicit_correction", "semantic_equivalence",
        ]
        with patch.object(demo, "classify_conflict") as classify, patch("builtins.print") as printing:
            classify.side_effect = [
                {
                    "classification": label,
                    "reason": "Test classification.",
                    "evidence": "",
                    "status": "completed",
                }
                for label in classifications
            ]
            demo.run_persistence_experiments()
        self.assertEqual(classify.call_count, 5)
        calls = classify.call_args_list
        self.assertEqual(
            [call.args[0]["value"] for call in calls],
            ["Python", "Python", "Java", "Java", "Rust"],
        )
        self.assertEqual(
            [call.args[1]["key"] for call in calls],
            ["preferred_language", "programming_language", "preferred_language",
             "programming_language", "preferred_language"],
        )
        printing.assert_any_call("\nAll 7 persistence experiments passed.")

    def test_experiments_reject_correct_operation_if_no_record_was_written(self):
        with (
            patch.object(demo, "persist_memory", return_value={
                "category": "preferences",
                "key": "programming_language",
                "operation": "CREATE",
                "reason": "No write actually occurred.",
            }),
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(AssertionError, "canonical record is missing"):
                demo.run_persistence_experiments()


if __name__ == "__main__":
    unittest.main()
