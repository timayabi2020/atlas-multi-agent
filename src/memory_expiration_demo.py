"""Evaluate memory expiry and lifecycle eligibility without storage side effects.

Expiration is inclusive at the deadline and uses timezone-aware timestamps.
Maintenance returns updated copies rather than mutating or deleting records.
"""

from memory_metadata_demo import MemoryRecord
from memory_retention_demo import apply_retention_policy
from datetime import datetime, timezone

def is_memory_expired(
    record: MemoryRecord,
    current_time: datetime | None = None
) -> bool:
    """Return whether expiry has been reached; records without an expiry never expire."""
    expires_at = record["expires_at"]
    if expires_at is None:
        return False

    expiration = datetime.fromisoformat(expires_at)
    now = current_time if current_time is not None else datetime.now(timezone.utc)
    if expiration.utcoffset() is None or now.utcoffset() is None:
        raise ValueError("Expiration and current_time must be timezone-aware.")
    return now >= expiration


def is_memory_retrievable(
    record: MemoryRecord,
    current_time: datetime | None = None
) -> bool:
    """Return whether a record is active and has not reached its expiration."""
    return record["status"] == "active" and not is_memory_expired(record, current_time)


def filter_retrievable_memories(
    records: list[MemoryRecord],
    current_time: datetime | None = None
) -> list[MemoryRecord]:
    """Select active, unexpired records against one timestamp without modifying inputs."""
    now = current_time if current_time is not None else datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("current_time must be timezone-aware.")
    return [
        record for record in records
        if is_memory_retrievable(record, now)
    ]

def mark_expired_memories(
    records: list[MemoryRecord],
    current_time: datetime | None = None
) -> list[MemoryRecord]:
    """Return record copies, marking due active memories expired without changing other metadata."""
    now = current_time if current_time is not None else datetime.now(timezone.utc)
    if now.utcoffset() is None:
        raise ValueError("current_time must be timezone-aware.")
    return [
        {
            **record,
            "status": (
                "expired"
                if record["status"] == "active" and is_memory_expired(record, now)
                else record["status"]
            ),
        }
        for record in records
    ]


def run_expiration_experiments() -> None:
    """Run ten local expiration and lifecycle checks with controlled timestamps."""
    from copy import deepcopy

    now = datetime.fromisoformat("2026-12-14T18:00:00+00:00")
    base: MemoryRecord = {
        "value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples.",
        "source": "automatic_extraction", "thread_id": "tim:001", "message_id": "message-001",
        "created_at": "2026-12-01T12:00:00+00:00",
        "updated_at": "2026-12-02T12:00:00+00:00",
        "expires_at": None, "version": 2, "status": "active",
    }
    future = "2026-12-15T18:00:00+00:00"
    past = "2026-12-13T18:00:00+00:00"
    records: list[MemoryRecord] = [
        {**base},
        {**base, "expires_at": future},
        {**base, "expires_at": past},
        {**base, "expires_at": now.isoformat()},
        {**base, "status": "archived", "expires_at": future},
        {**base, "status": "expired", "expires_at": future},
    ]
    original = deepcopy(records)
    scenarios = [
        ("Active memory with no expiration", True),
        ("Active memory with future expiration", True),
        ("Active memory with past expiration", False),
        ("Current time equals expiration", False),
        ("Archived memory with future expiration", False),
        ("Expired status with future expiration", False),
    ]
    for number, (record, (description, eligible)) in enumerate(zip(records, scenarios), start=1):
        result = filter_retrievable_memories([record], now)
        assert result == ([record] if eligible else []), f"Experiment {number}: incorrect eligibility."
        print(f"Experiment {number} PASS: {description} -> {'retrievable' if eligible else 'not retrievable'}.")

    filtered = filter_retrievable_memories(records, now)
    assert filtered == records[:2] and all(filtered[index] is records[index] for index in range(2))
    print("Experiment 7 PASS: mixed collection returns only the two eligible records, in order.")

    # Include an overdue archived record to ensure maintenance does not overwrite archive status.
    maintenance_records: list[MemoryRecord] = [
        *records, {**base, "status": "archived", "expires_at": past},
    ]
    original_maintenance = deepcopy(maintenance_records)
    marked = mark_expired_memories(maintenance_records, now)
    expected_statuses = ["active", "active", "expired", "expired", "archived", "expired", "archived"]
    assert marked == [
        {**record, "status": status}
        for record, status in zip(original_maintenance, expected_statuses)
    ]
    assert all(result is not record for result, record in zip(marked, maintenance_records))
    assert mark_expired_memories(marked, now) == marked
    print("Experiment 8 PASS: only due active records transition to expired; other metadata is unchanged.")

    assert records == original and maintenance_records == original_maintenance
    print("Experiment 9 PASS: all original records remain unchanged.")

    naive_now = now.replace(tzinfo=None)
    for operation in (is_memory_expired, filter_retrievable_memories, mark_expired_memories):
        try:
            if operation is is_memory_expired:
                is_memory_expired(records[1], naive_now)
            else:
                operation(records, naive_now)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Experiment 10: {operation.__name__} accepted a naive current_time.")
    naive_expiry: MemoryRecord = {**base, "expires_at": "2026-12-15T18:00:00"}
    try:
        is_memory_expired(naive_expiry, now)
    except ValueError:
        pass
    else:
        raise AssertionError("Experiment 10: timezone-naive expiration was accepted.")
    print("Experiment 10 PASS: timezone-naive current time and expiration raise ValueError.")
    print("\nAll 10 expiration experiments passed. No waiting, LLM, or database required.")


if __name__ == "__main__":
    run_expiration_experiments()