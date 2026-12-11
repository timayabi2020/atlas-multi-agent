import unittest
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

from intelligent_memory_deletion import (
    get_memory_inventory,
    process_memory_deletion,
    run_deletion_experiments,
)
from memory_deletion_agent import DeletionIntent, DeletionIntentResult


class GetMemoryInventoryTests(unittest.TestCase):
    def test_returns_only_category_and_key_for_exact_user(self):
        store = InMemoryStore()
        store.put(("tim", "profile"), "name", {"value": "Tim", "reason": "Example"})
        store.put(("tim", "preferences"), "programming_language", {"value": "Python"})
        store.put(("alex", "profile"), "name", {"value": "Alex"})
        store.put(("tim-other", "projects"), "current_project", {"value": "Other project"})
        inventory = get_memory_inventory("tim", store)
        self.assertCountEqual(inventory, [
            {"category": "profile", "key": "name"},
            {"category": "preferences", "key": "programming_language"},
        ])
        self.assertIsNotNone(store.get(("tim", "profile"), "name"))

    def test_retrieves_all_pages_including_exact_page_boundary(self):
        for count in (100, 125):
            with self.subTest(count=count):
                store = InMemoryStore()
                for index in range(count):
                    store.put(("tim", "projects"), f"project_{index}", {"value": str(index)})
                inventory = get_memory_inventory("tim", store)
                self.assertEqual(len(inventory), count)
                self.assertEqual(
                    {item["key"] for item in inventory},
                    {f"project_{index}" for index in range(count)},
                )
                self.assertTrue(all(item["category"] == "projects" for item in inventory))

    def test_unknown_user_returns_empty_inventory(self):
        self.assertEqual(get_memory_inventory("unknown", InMemoryStore()), [])

    def test_blank_user_is_rejected_before_search(self):
        store = InMemoryStore()
        with patch.object(InMemoryStore, "search") as search:
            with self.assertRaisesRegex(ValueError, "nonblank string"):
                get_memory_inventory(" ", store)
        search.assert_not_called()

    def test_namespace_without_category_is_reported_explicitly(self):
        store = InMemoryStore()
        store.put(("tim",), "name", {"value": "Tim"})
        with self.assertRaisesRegex(ValueError, "must include a category"):
            get_memory_inventory("tim", store)


class ProcessMemoryDeletionTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryStore()
        self.store.put(("tim", "profile"), "name", {"value": "Tim"})
        self.store.put(("tim", "preferences"), "programming_language", {"value": "Python"})
        self.store.put(("tim", "preferences"), "database_preference", {"value": "PostgreSQL"})
        self.store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
        self.message = "Forget my preferred programming language."

    def classification(
        self,
        intent: DeletionIntent = "delete_single",
        category: str | None = "preferences",
        key: str | None = "programming_language",
    ) -> DeletionIntentResult:
        return {
            "status": "completed",
            "intent": intent,
            "category": category,
            "key": key,
            "reason": "The user explicitly requested this scope.",
            "evidence": self.message,
        }

    def test_only_single_deletion_is_executed_without_affecting_other_users(self):
        for intent, category, key, expected_count in (
            ("delete_single", "preferences", "programming_language", 1),
            ("delete_category", "preferences", None, 0),
            ("delete_all", None, None, 0),
        ):
            with self.subTest(intent=intent):
                classification = self.classification(intent, category, key)
                before = get_memory_inventory("tim", self.store)
                with patch(
                    "intelligent_memory_deletion.classify_deletion_intent",
                    return_value=classification,
                ) as classify:
                    result = process_memory_deletion("tim", self.message, self.store)
                classify.assert_called_once_with(self.message, before)
                self.assertEqual(result["status"], "deleted" if expected_count else "unsupported")
                self.assertEqual(result["deleted_count"], expected_count)
                expected_remaining = [
                    item for item in before
                    if not (
                        expected_count
                        and item["category"] == category
                        and item["key"] == key
                    )
                ]
                self.assertCountEqual(
                    get_memory_inventory("tim", self.store), expected_remaining
                )
                self.assertEqual(
                    self.store.get(("alex", "preferences"), "programming_language").value,
                    {"value": "Rust"},
                )
                self.setUp()

    def test_non_deletion_ambiguity_and_failed_classification_preserve_store(self):
        failed = self.classification()
        failed.update(status="failed", error="Provider unavailable.")
        cases = [
            (self.classification("no_deletion", None, None), "no_deletion"),
            (self.classification("ambiguous", None, None), "clarification_required"),
            (failed, "failed"),
        ]
        for classification, status in cases:
            with self.subTest(status=status), patch(
                "intelligent_memory_deletion.classify_deletion_intent",
                return_value=classification,
            ), patch.object(InMemoryStore, "delete") as delete:
                result = process_memory_deletion("tim", self.message, self.store)
                self.assertEqual(result["status"], status)
                self.assertEqual(result["deleted_count"], 0)
                delete.assert_not_called()
        self.assertIn("Provider unavailable", result["reason"])

    def test_invalid_scope_or_target_is_rejected_before_deletion(self):
        cases = [
            self.classification(key="invented"),
            self.classification(category="other-user"),
            self.classification("delete_category", "missing", None),
            self.classification("delete_category", "preferences", "programming_language"),
            self.classification("delete_all", "preferences", None),
            self.classification("delete_all", None, "programming_language"),
        ]
        for classification in cases:
            with self.subTest(classification=classification), patch(
                "intelligent_memory_deletion.classify_deletion_intent",
                return_value=classification,
            ), patch.object(InMemoryStore, "delete") as delete:
                result = process_memory_deletion("tim", self.message, self.store)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["deleted_count"], 0)
                delete.assert_not_called()

    def test_empty_inventory_cannot_authorize_delete_all(self):
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            return_value=self.classification("delete_all", None, None),
        ), patch.object(InMemoryStore, "delete") as delete:
            result = process_memory_deletion("unknown", self.message, self.store)
        self.assertEqual(result["status"], "failed")
        delete.assert_not_called()

    def test_deletes_exact_inventory_key_without_redirecting_alias(self):
        self.store.put(("tim", "preferences"), "preferred_language", {"value": "Java"})
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            return_value=self.classification(key="preferred_language"),
        ):
            result = process_memory_deletion("tim", self.message, self.store)
        self.assertEqual(result["deleted_count"], 1)
        self.assertIsNone(self.store.get(("tim", "preferences"), "preferred_language"))
        self.assertIsNotNone(self.store.get(("tim", "preferences"), "programming_language"))

    def test_validates_inputs_before_store_or_classifier_access(self):
        for user_id, message in (("", self.message), (None, self.message), ("tim", " "), ("tim", None)):
            with self.subTest(user_id=user_id, message=message), patch.object(
                InMemoryStore, "search"
            ) as search, patch(
                "intelligent_memory_deletion.classify_deletion_intent"
            ) as classify:
                with self.assertRaisesRegex(ValueError, "nonblank string"):
                    process_memory_deletion(user_id, message, self.store)
                search.assert_not_called()
                classify.assert_not_called()

    def test_store_failure_propagates(self):
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            return_value=self.classification(),
        ), patch.object(InMemoryStore, "delete", side_effect=RuntimeError("Store unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                process_memory_deletion("tim", self.message, self.store)

    def test_missing_record_after_classification_returns_not_found(self):
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            return_value=self.classification(),
        ), patch.object(InMemoryStore, "get", return_value=None):
            result = process_memory_deletion("tim", self.message, self.store)
        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["deleted_count"], 0)

    def test_sequential_experiment_runner_checks_actual_store_contents(self):
        classifications = [
            self.classification("no_deletion", None, None),
            self.classification("no_deletion", None, None),
            self.classification("ambiguous", None, None),
            self.classification("delete_category", "preferences", None),
            self.classification("delete_all", None, None),
            self.classification("no_deletion", None, None),
            self.classification(),
            self.classification("delete_single", "projects", "current_project"),
            self.classification("delete_single", "preferences", "database_preference"),
        ]
        with patch(
            "intelligent_memory_deletion.classify_deletion_intent",
            side_effect=classifications,
        ) as classify, patch("builtins.print"):
            run_deletion_experiments()
        self.assertEqual(classify.call_count, 9)


if __name__ == "__main__":
    unittest.main()
