import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

import long_term_memory_demo as demo


class MemoryIsolationTests(unittest.TestCase):
    def setUp(self):
        store = patch.object(demo, "store", InMemoryStore())
        store.start()
        self.addCleanup(store.stop)
        self.profiles = {
            "tim": {
                "name": "Tim",
                "profession": "Software engineer",
                "programming_language": "Python",
                "database": "SQLite",
                "project": "Atlas",
            },
            "alex": {
                "name": "Alex",
                "profession": "Doctor",
                "programming_language": "JavaScript",
                "database": "MySQL",
                "project": "Sprout",
            },
        }
        for key in self.profiles["tim"]:
            for user_id, profile in self.profiles.items():
                demo.save_memory(user_id, "profile", key, {"value": profile[key]})

    def test_identical_keys_retrieve_only_the_requested_users_values(self):
        for user_id, profile in self.profiles.items():
            for key, value in profile.items():
                with self.subTest(user_id=user_id, key=key):
                    item = demo.get_memory(user_id, "profile", key)
                    assert item is not None, f"Missing {user_id}'s {key}"
                    self.assertEqual(item.namespace, (user_id, "profile"))
                    self.assertEqual(item.key, key)
                    self.assertEqual(item.value, {"value": value})
        self.assertIsNone(demo.get_memory("unknown-user", "profile", "name"))
        self.assertIsNone(demo.get_memory("tim", "profile", "unknown-key"))
        self.assertIsNone(demo.get_memory("tim", "other-category", "name"))

    def test_search_and_filters_cannot_return_the_other_users_records(self):
        for user_id, other_user in (("tim", "alex"), ("alex", "tim")):
            with self.subTest(user_id=user_id):
                results = demo.search_memories(user_id, "profile")
                self.assertEqual(
                    {item.key: item.value for item in results},
                    {key: {"value": value} for key, value in self.profiles[user_id].items()},
                )
                self.assertTrue(all(item.namespace == (user_id, "profile") for item in results))
                self.assertEqual(
                    demo.search_memories(
                        user_id, "profile", {"value": self.profiles[other_user]["name"]}
                    ),
                    [],
                )
                own_name = demo.search_memories(
                    user_id, "profile", {"value": self.profiles[user_id]["name"]}
                )
                self.assertEqual([item.key for item in own_name], ["name"])
        self.assertEqual(demo.search_memories("unknown-user", "profile"), [])

    def test_updating_the_same_key_does_not_overwrite_the_other_user(self):
        tim_before = demo.get_memory("tim", "profile", "database")
        alex_before = demo.get_memory("alex", "profile", "database")
        assert tim_before is not None and alex_before is not None
        demo.save_memory("tim", "profile", "database", {"value": "PostgreSQL"})
        tim_after = demo.get_memory("tim", "profile", "database")
        alex_after = demo.get_memory("alex", "profile", "database")
        assert tim_after is not None and alex_after is not None
        self.assertGreaterEqual(tim_after.created_at, tim_before.created_at)
        self.assertGreaterEqual(tim_after.updated_at, tim_before.updated_at)
        self.assertEqual(tim_before.value, {"value": "SQLite"})
        self.assertEqual(alex_after.created_at, alex_before.created_at)
        self.assertEqual(alex_after.updated_at, alex_before.updated_at)
        for user_id, database in (("tim", "PostgreSQL"), ("alex", "MySQL")):
            item = demo.get_memory(user_id, "profile", "database")
            assert item is not None
            self.assertEqual(item.value, {"value": database})
        demo.save_memory("alex", "profile", "database", {"value": "MariaDB"})
        for user_id, database in (("tim", "PostgreSQL"), ("alex", "MariaDB")):
            item = demo.get_memory(user_id, "profile", "database")
            assert item is not None
            self.assertEqual(item.value, {"value": database})

    def test_deleting_a_key_does_not_delete_the_other_users_record(self):
        demo.delete_memory("tim", "profile", "project")
        self.assertIsNone(demo.get_memory("tim", "profile", "project"))
        alex_project = demo.get_memory("alex", "profile", "project")
        assert alex_project is not None
        self.assertEqual(alex_project.value, {"value": "Sprout"})
        self.assertEqual(len(demo.search_memories("tim", "profile")), 4)
        self.assertEqual(len(demo.search_memories("alex", "profile")), 5)

    def test_updating_then_deleting_tims_database_preserves_alexs_record(self):
        alex_before = demo.get_memory("alex", "profile", "database")
        assert alex_before is not None
        demo.save_memory("tim", "profile", "database", {"value": "PostgreSQL"})
        demo.delete_memory("tim", "profile", "database")
        self.assertIsNone(demo.get_memory("tim", "profile", "database"))
        alex_after = demo.get_memory("alex", "profile", "database")
        assert alex_after is not None
        self.assertEqual(alex_after.value, {"value": "MySQL"})
        self.assertEqual(alex_after.value, alex_before.value)
        self.assertEqual(alex_after.created_at, alex_before.created_at)
        self.assertEqual(alex_after.updated_at, alex_before.updated_at)

    def test_namespace_listing_is_scoped_to_the_exact_user(self):
        for user_id in ("tim", "alex", "tim-other"):
            demo.save_memory(user_id, "preferences", "language", {"value": "English"})
        for user_id in ("tim", "alex"):
            with self.subTest(user_id=user_id):
                self.assertEqual(
                    set(demo.list_memory_namespaces(user_id)),
                    {(user_id, "profile"), (user_id, "preferences")},
                )
        self.assertEqual(demo.list_memory_namespaces("unknown-user"), [])

    def test_isolation_demo_runs_all_checks_together(self):
        with patch("builtins.print") as print_message:
            demo.run_isolation_demo()
        print_message.assert_any_call("\nAll memory isolation assertions passed.")


class StoreLifetimeTests(unittest.TestCase):
    def test_separate_store_instances_do_not_share_records(self):
        with patch("builtins.print") as print_message:
            demo.run_scope_demo()
        print_message.assert_any_call("store_a:", {"value": "Tim"})
        print_message.assert_any_call("store_b:", None)

    def test_record_is_lost_when_writer_exits_and_reader_restarts_without_seeding(self):
        outputs = []
        for mode in ("--scope-demo", "--check-restart"):
            completed = subprocess.run(
                [sys.executable, "-m", "long_term_memory_demo", mode],
                cwd=Path(demo.__file__).parent,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr + completed.stdout)
            outputs.append(completed.stdout)
        self.assertIn("store_a: {'value': 'Tim'}", outputs[0])
        self.assertIn("store_b: None", outputs[0])
        self.assertIn("After restart: None", outputs[1])
        self.assertNotIn("Tim's memories:", outputs[1])
        self.assertNotIn("All memory isolation assertions passed.", outputs[1])


if __name__ == "__main__":
    unittest.main()
