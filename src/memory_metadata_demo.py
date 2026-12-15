"""Construct versioned memory payloads with UTC timestamps and source provenance.

Creation and update return new dictionaries; neither helper authorizes a write
or applies retention policy. Local experiments run when executed directly.
"""

from typing import TypedDict, Literal
from datetime import datetime, timezone

# Category/key identify the store entry; they are not duplicated in this payload.
class MemoryRecord(TypedDict):
    value: str
    evidence: str
    reason: str
    source: str

    thread_id: str
    message_id: str

    created_at: str
    updated_at: str
    expires_at: str | None

    version: int
    status: Literal["active", "expired", "archived"]


def create_memory_record(
    incoming_memory: dict,
    thread_id: str,
    message_id: str
) -> MemoryRecord:
    """Create an active extracted-memory record; category and key remain store identifiers."""
    for name, value in (("thread_id", thread_id), ("message_id", message_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonblank string.")
    value = incoming_memory.get("value")
    evidence = incoming_memory.get("evidence")
    reason = incoming_memory.get("reason")
    for name, field in (("value", value), ("evidence", evidence), ("reason", reason)):
        if not isinstance(field, str) or not field.strip():
            raise ValueError(f"incoming_memory must contain a nonblank {name} string.")

    now = datetime.now(timezone.utc).isoformat()
    return {
        "value": value,
        "evidence": evidence,
        "reason": reason,
        "source": "automatic_extraction",
        "thread_id": thread_id,
        "message_id": message_id,
        "created_at": now,
        "updated_at": now,
        "expires_at": None,
        "version": 1,
        "status": "active",
    }

def update_memory_record(
    existing_memory: MemoryRecord,
    incoming_memory: dict,
    thread_id: str,
    message_id: str
) -> MemoryRecord:
    """Apply an authorized update without changing creation time or retention metadata."""
    version = existing_memory["version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError("existing_memory version must be a positive integer.")

    updated = create_memory_record(incoming_memory, thread_id, message_id)
    return {
        **existing_memory,
        **updated,
        "created_at": existing_memory["created_at"],
        "expires_at": existing_memory["expires_at"],
        "status": existing_memory["status"],
        "version": version + 1,
    }


def run_metadata_experiments() -> None:
    """Run seven local assertions for authorized memory creation and updates."""
    from copy import deepcopy

    python_candidate = {
        "value": "Python", "evidence": "I prefer Python.", "reason": "Tailor code examples.",
    }
    original_candidate = deepcopy(python_candidate)
    python_record = create_memory_record(python_candidate, "tim:001", "message-001")
    original_record = deepcopy(python_record)
    assert python_record["value"] == "Python"
    assert python_record["status"] == "active" and python_record["version"] == 1
    print("Experiment 1 PASS: created active Python memory, version 1.")

    java_candidate = {
        "value": "Java", "evidence": "I now prefer Java.", "reason": "Preference changed.",
    }
    java_record = update_memory_record(python_record, java_candidate, "tim:002", "message-002")
    original_java = deepcopy(java_record)
    assert java_record["value"] == "Java" and java_record["version"] == 2
    print("Experiment 2 PASS: updated Python to Java, version 2.")

    rust_candidate = {
        "value": "Rust", "evidence": "I now prefer Rust.", "reason": "Preference changed again.",
    }
    rust_record = update_memory_record(java_record, rust_candidate, "tim:003", "message-003")
    assert rust_record["value"] == "Rust" and rust_record["version"] == 3
    assert rust_record["evidence"] == rust_candidate["evidence"]
    assert rust_record["reason"] == rust_candidate["reason"]
    print("Experiment 3 PASS: updated Java to Rust, version 3.")

    assert python_record["created_at"] == java_record["created_at"] == rust_record["created_at"]
    timestamps = [
        datetime.fromisoformat(record["updated_at"])
        for record in (python_record, java_record, rust_record)
    ]
    assert timestamps[0] <= timestamps[1] <= timestamps[2]
    print("Experiment 4 PASS: creation timestamp unchanged:", rust_record["created_at"])

    assert (rust_record["thread_id"], rust_record["message_id"]) == ("tim:003", "message-003")
    assert rust_record["source"] == "automatic_extraction"
    print("Experiment 5 PASS: latest provenance is tim:003 / message-003.")

    assert python_record == original_record and java_record == original_java
    assert python_candidate == original_candidate
    print("Experiment 6 PASS: original input record and previous versions remain unchanged.")

    expiring_record: MemoryRecord = {
        **rust_record, "expires_at": "2030-01-01T00:00:00+00:00",
    }
    original_expiring = deepcopy(expiring_record)
    updated_expiring = update_memory_record(
        expiring_record, java_candidate, "tim:004", "message-004"
    )
    assert updated_expiring["expires_at"] == original_expiring["expires_at"]
    assert updated_expiring["created_at"] == original_expiring["created_at"]
    assert updated_expiring["value"] == "Java" and updated_expiring["version"] == 4
    assert expiring_record == original_expiring
    print("Experiment 7 PASS: existing expiration preserved:", updated_expiring["expires_at"])
    print("\nAll 7 metadata experiments passed. No LLM, workflow, or database was used.")


if __name__ == "__main__":
    run_metadata_experiments()