import unittest
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

from memory_deletion_demo import delete_memory


class DeleteMemoryTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryStore()
        self.namespace = ("tim", "preferences")
        self.store.put(self.namespace, "programming_language", {"value": "Python"})
        self.store.put(("alex", "preferences"), "programming_language", {"value": "Rust"})
        self.store.put(("tim", "projects"), "programming_language", {"value": "Java"})

    def test_alias_deletes_canonical_record_without_affecting_other_namespaces(self):
        result = delete_memory("tim", "preferences", "preferred_language", self.store)
        self.assertEqual(result, {
            "status": "deleted",
            "category": "preferences",
            "key": "programming_language",
            "reason": "Memory successfully deleted.",
        })
        self.assertIsNone(self.store.get(self.namespace, "programming_language"))
        for namespace, expected in (
            (("alex", "preferences"), "Rust"),
            (("tim", "projects"), "Java"),
        ):
            memory = self.store.get(namespace, "programming_language")
            assert memory is not None
            self.assertEqual(memory.value, {"value": expected})

    def test_repeated_deletion_reports_not_found_with_canonical_key(self):
        delete_memory("tim", "preferences", "programming_language", self.store)
        with patch.object(InMemoryStore, "delete") as delete:
            result = delete_memory("tim", "preferences", "preferred_language", self.store)
        self.assertEqual(result["status"], "not_found")
        self.assertEqual(result["key"], "programming_language")
        delete.assert_not_called()

    def test_unknown_keys_and_categories_use_original_key(self):
        for category, key in (("profile", "nickname"), ("decisions", "atlas_database")):
            with self.subTest(category=category):
                self.store.put(("tim", category), key, {"value": "Example"})
                result = delete_memory("tim", category, key, self.store)
                self.assertEqual(result["status"], "deleted")
                self.assertEqual(result["key"], key)
                self.assertIsNone(self.store.get(("tim", category), key))

    def test_unknown_user_does_not_delete_another_users_memory(self):
        result = delete_memory("unknown", "preferences", "preferred_language", self.store)
        self.assertEqual(result["status"], "not_found")
        self.assertIsNotNone(self.store.get(self.namespace, "programming_language"))

    def test_blank_identifiers_fail_before_accessing_store(self):
        for user_id, category, key in (
            ("", "preferences", "programming_language"),
            ("tim", " ", "programming_language"),
            ("tim", "preferences", "\n"),
        ):
            with self.subTest(user_id=user_id, category=category, key=key):
                with patch.object(InMemoryStore, "get") as get:
                    with self.assertRaisesRegex(ValueError, "must be a nonblank string"):
                        delete_memory(user_id, category, key, self.store)
                get.assert_not_called()

    def test_store_failure_is_not_reported_as_success(self):
        with patch.object(InMemoryStore, "delete", side_effect=RuntimeError("Store unavailable")):
            with self.assertRaisesRegex(RuntimeError, "Store unavailable"):
                delete_memory("tim", "preferences", "preferred_language", self.store)
        self.assertIsNotNone(self.store.get(self.namespace, "programming_language"))


if __name__ == "__main__":
    unittest.main()
