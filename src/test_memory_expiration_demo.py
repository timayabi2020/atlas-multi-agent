import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from memory_expiration_demo import (
    filter_retrievable_memories,
    is_memory_expired,
    is_memory_retrievable,
    mark_expired_memories,
)
from memory_metadata_demo import create_memory_record


class IsMemoryExpiredTests(unittest.TestCase):
    def setUp(self):
        self.record = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        self.record["expires_at"] = "2026-12-14T18:00:00+00:00"
        self.expiration = datetime.fromisoformat(self.record["expires_at"])

    def test_expiration_boundary_and_inputs_remain_unchanged(self):
        original = deepcopy(self.record)
        for delta, expected in ((-1, False), (0, True), (1, True)):
            with self.subTest(delta=delta):
                self.assertEqual(
                    is_memory_expired(self.record, self.expiration + timedelta(microseconds=delta)),
                    expected,
                )
                self.assertEqual(self.record, original)

    def test_no_expiration_never_expires(self):
        self.record["expires_at"] = None
        self.assertFalse(is_memory_expired(self.record, self.expiration))
        self.assertFalse(is_memory_expired(self.record))

    def test_compares_instants_across_timezone_offsets(self):
        self.record["expires_at"] = "2026-12-14T21:00:00+03:00"
        self.assertTrue(is_memory_expired(self.record, self.expiration))
        self.assertFalse(is_memory_expired(self.record, self.expiration - timedelta(seconds=1)))

    def test_defaults_to_current_utc_time(self):
        with patch("memory_expiration_demo.datetime") as clock:
            clock.fromisoformat.return_value = self.expiration
            clock.now.return_value = self.expiration
            self.assertTrue(is_memory_expired(self.record))
            clock.now.assert_called_once_with(timezone.utc)

    def test_malformed_or_naive_timestamps_raise_explicitly(self):
        self.record["expires_at"] = "invalid"
        with self.assertRaises(ValueError):
            is_memory_expired(self.record, self.expiration)
        self.record["expires_at"] = "2026-12-14T18:00:00"
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            is_memory_expired(self.record, self.expiration)
        self.record["expires_at"] = self.expiration.isoformat()
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            is_memory_expired(self.record, datetime(2026, 12, 14, 18))


class IsMemoryRetrievableTests(unittest.TestCase):
    def test_requires_active_status_and_unexpired_record_without_mutation(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        base = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        for status in ("active", "expired", "archived"):
            for expiry in (
                None,
                (now + timedelta(seconds=1)).isoformat(),
                now.isoformat(),
                (now - timedelta(seconds=1)).isoformat(),
            ):
                with self.subTest(status=status, expiry=expiry):
                    record = {**base, "status": status, "expires_at": expiry}
                    original = deepcopy(record)
                    expected = status == "active" and (
                        expiry is None or datetime.fromisoformat(expiry) > now
                    )
                    self.assertEqual(is_memory_retrievable(record, now), expected)
                    self.assertEqual(record, original)


class FilterRetrievableMemoriesTests(unittest.TestCase):
    def test_selects_only_active_unexpired_records_preserving_order_and_inputs(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        base = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        records = [
            {**base, "expires_at": None},
            {**base, "expires_at": (now + timedelta(seconds=1)).isoformat()},
            {**base, "expires_at": now.isoformat()},
            {**base, "expires_at": (now - timedelta(seconds=1)).isoformat()},
            {**base, "status": "expired", "expires_at": None},
            {**base, "status": "archived", "expires_at": (now + timedelta(days=1)).isoformat()},
        ]
        original = deepcopy(records)
        result = filter_retrievable_memories(records, now)
        self.assertEqual(result, records[:2])
        self.assertIs(result[0], records[0])
        self.assertIs(result[1], records[1])
        self.assertIsNot(result, records)
        self.assertEqual(records, original)

    def test_captures_default_clock_once_and_passes_same_timestamp_to_every_record(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        base = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        records = [dict(base), dict(base)]
        with patch("memory_expiration_demo.datetime") as clock, patch(
            "memory_expiration_demo.is_memory_expired", return_value=False
        ) as expired:
            clock.now.return_value = now
            self.assertEqual(filter_retrievable_memories(records), records)
        clock.now.assert_called_once_with(timezone.utc)
        self.assertEqual([call.args for call in expired.call_args_list], [(record, now) for record in records])

    def test_explicit_timestamp_does_not_read_clock_and_empty_input_returns_empty_list(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        with patch("memory_expiration_demo.datetime") as clock:
            self.assertEqual(filter_retrievable_memories([], now), [])
            clock.now.assert_not_called()
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            filter_retrievable_memories([], datetime(2026, 12, 14, 18))


class MarkExpiredMemoriesTests(unittest.TestCase):
    def test_only_due_active_records_change_status_without_mutating_any_input(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        base = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        records = [
            {**base, "expires_at": None},
            {**base, "expires_at": (now + timedelta(seconds=1)).isoformat()},
            {**base, "expires_at": now.isoformat()},
            {**base, "expires_at": (now - timedelta(seconds=1)).isoformat()},
            {**base, "status": "expired", "expires_at": None},
            {**base, "status": "archived", "expires_at": (now - timedelta(days=1)).isoformat()},
        ]
        original = deepcopy(records)
        result = mark_expired_memories(records, now)
        expected_statuses = ["active", "active", "expired", "expired", "expired", "archived"]
        self.assertEqual(result, [
            {**record, "status": status}
            for record, status in zip(original, expected_statuses)
        ])
        self.assertEqual(records, original)
        self.assertIsNot(result, records)
        for updated, record in zip(result, records):
            self.assertIsNot(updated, record)
        self.assertEqual(mark_expired_memories(result, now), result)
        self.assertEqual(filter_retrievable_memories(result, now), records[:2])

    def test_uses_one_clock_read_and_one_reference_for_all_active_records(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        base = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        records = [dict(base), dict(base)]
        with patch("memory_expiration_demo.datetime") as clock, patch(
            "memory_expiration_demo.is_memory_expired", return_value=True
        ) as expired:
            clock.now.return_value = now
            result = mark_expired_memories(records)
        clock.now.assert_called_once_with(timezone.utc)
        self.assertEqual([call.args for call in expired.call_args_list], [(record, now) for record in records])
        self.assertTrue(all(record["status"] == "expired" for record in result))

    def test_invalid_expiration_raises_without_partial_input_mutation(self):
        now = datetime(2026, 12, 14, 18, tzinfo=timezone.utc)
        base = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
        records = [{**base, "expires_at": now.isoformat()}, {**base, "expires_at": "invalid"}]
        original = deepcopy(records)
        with self.assertRaises(ValueError):
            mark_expired_memories(records, now)
        self.assertEqual(records, original)
        self.assertEqual(mark_expired_memories([], now), [])
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            mark_expired_memories([], datetime(2026, 12, 14, 18))


if __name__ == "__main__":
    unittest.main()
