"""Apply category-based fixed, sliding, or indefinite retention to record copies.

Fixed expiration is anchored to creation; sliding expiration follows the latest
update. Helpers calculate metadata only and never delete or write stored records.
"""

from memory_metadata_demo import (
    MemoryRecord,
    create_memory_record,
    update_memory_record
)

from typing import TypedDict, Literal
from datetime import datetime, timedelta


class RetentionPolicy(TypedDict):
    retention_days: int | None
    mode: Literal["fixed", "sliding", "indefinite"]

RETENTION_POLICIES: dict[str, RetentionPolicy] = {
    "profile": {
        "retention_days": None,
        "mode": "indefinite"
    },
    "preferences": {
        "retention_days": 365,
        "mode": "sliding"
    },
    "projects": {
        "retention_days": 90,
        "mode": "sliding"
    },
    "episodic": {
        "retention_days": 30,
        "mode": "fixed"
    },
    "temporary": {
        "retention_days": 1,
        "mode": "fixed"
    },
}

def get_retention_policy(
    category: str
) -> RetentionPolicy:
    """Return a policy copy, defaulting unknown categories to 30 days of fixed retention."""
    return RETENTION_POLICIES.get(
        category,
        {"retention_days": 30, "mode": "fixed"},
    ).copy()

def calculate_expiration(
    record: MemoryRecord,
    policy: RetentionPolicy
) -> str | None:
    """Calculate ISO expiry from creation (fixed) or last update (sliding), without mutation."""
    mode = policy["mode"]
    if mode == "indefinite":
        return None
    if mode not in ("fixed", "sliding"):
        raise ValueError("Retention mode must be fixed, sliding, or indefinite.")

    days = policy["retention_days"]
    if isinstance(days, bool) or not isinstance(days, int) or days < 0:
        raise ValueError("Fixed and sliding retention require nonnegative integer retention_days.")
    reference = record["created_at"] if mode == "fixed" else record["updated_at"]
    return (datetime.fromisoformat(reference) + timedelta(days=days)).isoformat()

def apply_retention_policy(
    category: str,
    record: MemoryRecord
) -> MemoryRecord:
    """Return a new record with policy-derived expiry, preserving all other metadata."""
    policy = get_retention_policy(category)
    expires_at = calculate_expiration(record, policy)
    return {**record, "expires_at": expires_at}


def run_retention_experiments() -> None:
    """Run nine local retention checks with controlled creation and update timestamps."""
    from copy import deepcopy
    from unittest.mock import patch

    created = datetime.fromisoformat("2025-01-01T12:00:00+00:00")
    updated = datetime.fromisoformat("2025-02-01T12:00:00+00:00")
    later = datetime.fromisoformat("2025-03-01T12:00:00+00:00")
    with patch("memory_metadata_demo.datetime") as clock:
        clock.now.return_value = created
        record = create_memory_record(
            {"value": "Python", "evidence": "I prefer Python.", "reason": "Tailor examples."},
            "tim:001", "message-001",
        )
    record["updated_at"] = updated.isoformat()
    original = deepcopy(record)
    experiments = [
        ("profile", None),
        ("preferences", "2026-02-01T12:00:00+00:00"),
        ("projects", "2025-05-02T12:00:00+00:00"),
        ("episodic", "2025-01-31T12:00:00+00:00"),
        ("temporary", "2025-01-02T12:00:00+00:00"),
        ("unknown", "2025-01-31T12:00:00+00:00"),
    ]
    for number, (category, expected_expiry) in enumerate(experiments, start=1):
        result = apply_retention_policy(category, record)
        assert result == {**original, "expires_at": expected_expiry}, (
            f"Experiment {number}: unexpected record changes or expiration."
        )
        assert result is not record and record == original
        print(f"Experiment {number} PASS: {category} expires_at = {result['expires_at']}")

    incoming = {"value": "Java", "evidence": "I now prefer Java.", "reason": "Preference changed."}
    for number, category, expected_expiry in (
        (7, "preferences", "2026-03-01T12:00:00+00:00"),
        (8, "episodic", "2025-01-31T12:00:00+00:00"),
    ):
        retained = apply_retention_policy(category, record)
        original_retained = deepcopy(retained)
        with patch("memory_metadata_demo.datetime") as clock:
            clock.now.return_value = later
            changed = update_memory_record(retained, incoming, "tim:002", "message-002")
        original_changed = deepcopy(changed)
        assert changed["expires_at"] == retained["expires_at"], "Update must preserve expiry until policy is applied."
        result = apply_retention_policy(category, changed)
        assert result["expires_at"] == expected_expiry
        assert result == {**original_changed, "expires_at": expected_expiry}
        assert result["version"] == 2 and result["updated_at"] == later.isoformat()
        assert retained == original_retained and changed == original_changed
        if number == 7:
            assert datetime.fromisoformat(result["expires_at"]) > datetime.fromisoformat(retained["expires_at"])
        else:
            assert result["expires_at"] == retained["expires_at"]
        print(f"Experiment {number} PASS: {category} after update expires_at = {result['expires_at']}")

    assert record == original
    print("Experiment 9 PASS: original record remains unchanged.")
    print("\nAll 9 retention experiments passed. No waiting, LLM, or database required.")


if __name__ == "__main__":
    run_retention_experiments()