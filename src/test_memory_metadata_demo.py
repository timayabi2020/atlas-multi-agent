import unittest
from copy import deepcopy
from datetime import datetime, timezone

from memory_metadata_demo import create_memory_record, update_memory_record


class CreateMemoryRecordTests(unittest.TestCase):
    def test_preserves_extracted_text_and_initializes_provenance_and_lifecycle(self):
        candidate = {
            "category": "preferences",
            "key": "programming_language",
            "value": "  Python  ",
            "evidence": "I prefer Python.",
            "reason": " Tailor code examples. ",
        }
        original = deepcopy(candidate)
        before = datetime.now(timezone.utc)
        record = create_memory_record(candidate, "tim:001", "message-001")
        after = datetime.now(timezone.utc)
        self.assertEqual(record, {
            "value": candidate["value"],
            "evidence": candidate["evidence"],
            "reason": candidate["reason"],
            "source": "automatic_extraction",
            "thread_id": "tim:001",
            "message_id": "message-001",
            "created_at": record["created_at"],
            "updated_at": record["created_at"],
            "expires_at": None,
            "version": 1,
            "status": "active",
        })
        created_at = datetime.fromisoformat(record["created_at"])
        self.assertEqual(created_at.tzinfo, timezone.utc)
        self.assertLessEqual(before, created_at)
        self.assertLessEqual(created_at, after)
        self.assertEqual(candidate, original)

    def test_incoming_metadata_cannot_override_new_record_metadata(self):
        candidate = {
            "value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples.",
            "source": "untrusted", "thread_id": "other:thread", "message_id": "other-message",
            "created_at": "old", "updated_at": "old", "expires_at": "old",
            "version": 99, "status": "archived",
        }
        original = deepcopy(candidate)
        record = create_memory_record(candidate, "tim:001", "message-001")
        self.assertEqual(record["source"], "automatic_extraction")
        self.assertEqual((record["thread_id"], record["message_id"]), ("tim:001", "message-001"))
        self.assertNotEqual(record["created_at"], "old")
        self.assertEqual(record["created_at"], record["updated_at"])
        self.assertIsNone(record["expires_at"])
        self.assertEqual((record["version"], record["status"]), (1, "active"))
        self.assertEqual(candidate, original)

    def test_rejects_missing_blank_or_nonstring_required_fields(self):
        candidate = {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."}
        for field in candidate:
            missing = dict(candidate)
            del missing[field]
            with self.subTest(field=field, missing=True):
                with self.assertRaisesRegex(ValueError, field):
                    create_memory_record(missing, "tim:001", "message-001")
            for invalid in (None, "", " \n ", 123):
                with self.subTest(field=field, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, field):
                        create_memory_record({**candidate, field: invalid}, "tim:001", "message-001")
        for invalid in (None, "", " \n ", 123):
            for thread_id, message_id, field in (
                (invalid, "message-001", "thread_id"), ("tim:001", invalid, "message_id"),
            ):
                with self.subTest(field=field, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, field):
                        create_memory_record(candidate, thread_id, message_id)


class UpdateMemoryRecordTests(unittest.TestCase):
    def test_updates_value_provenance_and_version_without_mutating_inputs_or_retention(self):
        for expiry in (None, "2030-01-01T00:00:00+00:00"):
            for status in ("active", "expired", "archived"):
                with self.subTest(expiry=expiry, status=status):
                    existing = create_memory_record(
                        {"value": "Python", "evidence": "I prefer Python.", "reason": "Old fact."},
                        "tim:001", "message-001",
                    )
                    existing.update(
                        created_at="2025-01-01T00:00:00+00:00",
                        updated_at="2025-02-01T00:00:00+00:00",
                        expires_at=expiry, status=status, version=3,
                    )
                    incoming = {
                        "value": " Java ", "evidence": "I now prefer Java.", "reason": " New fact. ",
                        "created_at": "untrusted", "expires_at": None, "version": 99,
                        "status": "active", "thread_id": "wrong", "message_id": "wrong",
                    }
                    original_existing, original_incoming = deepcopy(existing), deepcopy(incoming)
                    before = datetime.now(timezone.utc)
                    result = update_memory_record(existing, incoming, "tim:002", "message-002")
                    after = datetime.now(timezone.utc)
                    self.assertEqual(result, {
                        **original_existing,
                        "value": " Java ", "evidence": "I now prefer Java.", "reason": " New fact. ",
                        "source": "automatic_extraction", "thread_id": "tim:002",
                        "message_id": "message-002", "version": 4,
                        "updated_at": result["updated_at"],
                    })
                    updated_at = datetime.fromisoformat(result["updated_at"])
                    self.assertEqual(updated_at.tzinfo, timezone.utc)
                    self.assertLessEqual(before, updated_at)
                    self.assertLessEqual(updated_at, after)
                    self.assertIsNot(result, existing)
                    self.assertEqual(existing, original_existing)
                    self.assertEqual(incoming, original_incoming)
                    again = update_memory_record(result, incoming, "tim:003", "message-003")
                    self.assertEqual(again["version"], 5)
                    self.assertEqual(result["version"], 4)

    def test_invalid_update_inputs_leave_existing_record_unchanged(self):
        candidate = {"value": "Python", "evidence": "I prefer Python.", "reason": "Durable fact."}
        existing = create_memory_record(candidate, "tim:001", "message-001")
        original = deepcopy(existing)
        cases = [
            ({**candidate, "value": ""}, "tim:002", "message-002"),
            ({**candidate, "evidence": None}, "tim:002", "message-002"),
            ({**candidate, "reason": " "}, "tim:002", "message-002"),
            (candidate, "", "message-002"),
            (candidate, "tim:002", None),
        ]
        for incoming, thread_id, message_id in cases:
            with self.subTest(incoming=incoming, thread_id=thread_id, message_id=message_id):
                with self.assertRaises(ValueError):
                    update_memory_record(existing, incoming, thread_id, message_id)
                self.assertEqual(existing, original)
        for invalid_version in (0, -1, True, "1", None):
            with self.subTest(version=invalid_version):
                invalid = {**existing, "version": invalid_version}
                original_invalid = deepcopy(invalid)
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    update_memory_record(invalid, candidate, "tim:002", "message-002")
                self.assertEqual(invalid, original_invalid)


if __name__ == "__main__":
    unittest.main()
