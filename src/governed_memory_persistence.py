"""Persist memory candidates only after governance and conflict resolution.

Stored identities use (user, category) namespaces and canonical keys. Writes
attach lifecycle, retention, provenance, sensitivity, and consent metadata.
"""

from typing import TypedDict, Literal

from langgraph.store.base import BaseStore

from memory_canonicalization_demo import canonicalize_key
from memory_resolution_demo import resolve_memory
from memory_conflict_agent import classify_conflict

from memory_metadata_demo import (
    create_memory_record,
    update_memory_record
)

from memory_retention_demo import apply_retention_policy
from memory_expiration_demo import is_memory_retrievable

from intelligent_memory_governance import (
    govern_memory_candidate
)
from telemetry import trace_operation


MemoryOperation = Literal[
    "CREATE",
    "UPDATE",
    "NO_OP",
    "CONFLICT",
    "DENIED",
    "REQUIRE_CONSENT",
    "FAILED"
]


# Non-write outcomes retain the existing version when one is available.
class GovernedPersistenceResult(TypedDict):
    category: str
    key: str
    operation: MemoryOperation
    reason: str
    governance_decision: str | None
    version: int | None


@trace_operation("memory_persistence")
def persist_governed_memory(
    user_id: str,
    incoming_memory: dict,
    user_message: str,
    thread_id: str,
    message_id: str,
    store: BaseStore,
    memory_enabled: bool = True
) -> GovernedPersistenceResult:
    """Evaluate one candidate and return its explicit storage operation.

    Governance precedes store access. Existing inactive records are not
    reactivated implicitly, and differing values require a confirmed semantic
    change before an update. Denials and unresolved conflicts do not write.
    """
    category = ""
    key = ""
    governance_decision = None

    def result(
        operation: MemoryOperation,
        reason: str,
        version: int | None = None
    ) -> GovernedPersistenceResult:

        return {
            "category": category,
            "key": key,
            "operation": operation,
            "reason": reason,
            "governance_decision": governance_decision,
            "version": version
        }

    try:

        # 1. Validate identity and candidate

        if not isinstance(incoming_memory, dict):
            return result(
                "FAILED",
                "Invalid memory candidate."
            )

        category = incoming_memory.get("category", "")
        key = incoming_memory.get("key", "")

        for field in (
            user_id,
            thread_id,
            message_id,
            category,
            key,
            user_message,
            incoming_memory.get("value"),
            incoming_memory.get("evidence"),
            incoming_memory.get("reason")
        ):

            if not isinstance(field, str) or not field.strip():

                return result(
                    "FAILED",
                    "Required memory information is missing."
                )

        if not thread_id.startswith(f"{user_id}:"):

            return result(
                "FAILED",
                "Thread ownership validation failed."
            )

        if not isinstance(memory_enabled, bool):

            return result(
                "FAILED",
                "Invalid memory setting."
            )

        if not memory_enabled:

            governance_decision = "DENY"

            return result(
                "DENIED",
                "Memory is disabled."
            )

        # 2. Evaluate governance before accessing storage

        governance = govern_memory_candidate(
            memory_candidate=incoming_memory,
            user_message=user_message,
            memory_enabled=memory_enabled
        )

        governance_decision = governance["decision"]

        if governance["status"] != "completed":

            return result(
                "DENIED",
                "Governance evaluation failed."
            )

        if governance_decision == "REQUIRE_CONSENT":

            return result(
                "REQUIRE_CONSENT",
                governance["reason"]
            )

        if governance_decision != "ALLOW":

            return result(
                "DENIED",
                governance["reason"]
            )

        # 3. Canonicalize memory identity

        key = canonicalize_key(category, key)

        namespace = (user_id, category)

        existing = store.get(namespace, key)

        existing_memory = (
            existing.value
            if existing is not None
            else None
        )

        # 4. Prevent implicit reactivation of inactive records

        if existing_memory is not None:

            if not is_memory_retrievable(existing_memory):

                return result(
                    "CONFLICT",
                    "Existing memory is expired or archived. "
                    "Delete it before creating a new record.",
                    existing_memory["version"]
                )

        # 5. Resolve the memory operation

        resolution = resolve_memory(
            existing_memory,
            incoming_memory
        )

        operation = resolution["operation"]
        reason = resolution["reason"]

        # 6. Resolve semantic conflicts

        if operation == "CONFLICT":

            classification = classify_conflict(
                existing_memory,
                incoming_memory,
                user_message
            )

            if classification["status"] != "completed":

                return result(
                    "CONFLICT",
                    "Conflict classification failed.",
                    existing_memory["version"]
                )

            label = classification["classification"]

            if label in (
                "explicit_correction",
                "confirmed_change"
            ):

                operation = "UPDATE"

            elif label == "semantic_equivalence":

                operation = "NO_OP"

            reason = classification["reason"]

        # 7. Preserve existing memory for non-write operations

        if operation in ("NO_OP", "CONFLICT"):

            return result(
                operation,
                reason,
                existing_memory["version"]
                if existing_memory is not None
                else None
            )

        # 8. Create or update lifecycle metadata

        if operation == "CREATE":

            record = create_memory_record(
                incoming_memory,
                thread_id,
                message_id
            )

        elif operation == "UPDATE":

            record = update_memory_record(
                existing_memory,
                incoming_memory,
                thread_id,
                message_id
            )

        else:

            return result(
                "FAILED",
                "Unsupported memory operation."
            )

        # 9. Apply retention policy

        record = apply_retention_policy(
            category,
            record
        )

        # 10. Attach governance metadata

        record = {
            **record,
            "sensitivity": governance["sensitivity"],
            "consent": governance["consent"],
            "governance_decision": governance_decision
        }

        # 11. Reject already-expired records

        if not is_memory_retrievable(record):

            return result(
                "CONFLICT",
                "Retention policy does not permit "
                "this record to remain active."
            )

        # 12. Persist the authorized memory

        store.put(
            namespace,
            key,
            record
        )

        return result(
            operation,
            reason,
            record["version"]
        )

    except Exception as exc:

        print(
            "Governed persistence failed: "
            f"{type(exc).__name__}"
        )

        return result(
            "FAILED",
            "Memory persistence could not be completed."
        )
