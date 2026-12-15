"""Manage explicit memory instructions and retrieve approved user context.

Identity naming checks prevent accidental cross-user routing but are not
authentication. Retrieval is read-only and excludes legacy or ineligible records.
"""

import json

from typing import TypedDict, Literal
from datetime import datetime, timezone

from langgraph.store.base import BaseStore

from memory_extraction_agent import (
    extract_memories,
    validate_memory_candidate
)

from intelligent_memory_deletion import (
    process_memory_deletion,
    DeletionExecutionResult
)

from governed_memory_persistence import (
    persist_governed_memory,
    GovernedPersistenceResult
)

from memory_expiration_demo import (
    is_memory_retrievable
)

from memory_canonicalization_demo import (
    canonicalize_key
)

from token_utils import count_tokens
from telemetry import trace_operation


# Retrieval exposes a reduced payload, not the full stored provenance record.
class RetrievedMemory(TypedDict):
    category: str
    key: str
    value: str
    version: int
    updated_at: str


# Policy denials remain per-candidate outcomes, separate from processing errors.
class MemoryProcessingResult(TypedDict):
    status: Literal[
        "completed",
        "completed_with_errors",
        "deletion_processed",
        "disabled",
        "failed"
    ]

    deletion: DeletionExecutionResult | None
    extracted_count: int
    persistence: list[GovernedPersistenceResult]
    reason: str


class MemoryManager:
    """Coordinate memory operations against a caller-owned LangGraph store."""

    def __init__(self, store: BaseStore):
        """Retain the store; the caller remains responsible for closing it."""
        self.store = store

    @staticmethod
    def validate_user(user_id: str):
        """Require a nonblank, trimmed identity without the thread separator."""
        if (
            not isinstance(user_id, str)
            or not user_id.strip()
            or ":" in user_id
            or user_id != user_id.strip()
        ):

            raise ValueError("Invalid user identity.")

    @classmethod
    def validate_identity(
        cls,
        user_id: str,
        thread_id: str,
        message_id: str
    ):
        """Validate identity syntax and thread prefix, not authenticated ownership."""
        cls.validate_user(user_id)

        prefix = f"{user_id}:"

        if (
            not isinstance(thread_id, str)
            or not thread_id.startswith(prefix)
            or not thread_id[len(prefix):].strip()
        ):

            raise ValueError(
                "Thread ownership validation failed."
            )

        if (
            not isinstance(message_id, str)
            or not message_id.strip()
        ):

            raise ValueError("Invalid message identity.")

    @trace_operation("memory_processing")
    def process_message(
        self,
        user_id: str,
        user_message: str,
        thread_id: str,
        message_id: str,
        memory_enabled: bool = True
    ) -> MemoryProcessingResult:
        """Process deletion first, then extract and govern durable candidates.

        Deletion remains available when new storage is disabled. All candidates
        are validated before persistence, but permitted writes are individual,
        not an atomic batch. Processing failures are returned in status/reason.
        """
        result: MemoryProcessingResult = {
            "status": "failed",
            "deletion": None,
            "extracted_count": 0,
            "persistence": [],
            "reason": ""
        }

        try:

            # 1. Validate the request

            self.validate_identity(
                user_id,
                thread_id,
                message_id
            )

            if (
                not isinstance(user_message, str)
                or not user_message.strip()
            ):

                raise ValueError("Invalid user message.")

            if not isinstance(memory_enabled, bool):

                raise ValueError("Invalid memory setting.")

            # 2. Process deletion before extraction
            # Deletion remains available when memory is disabled.

            deletion = process_memory_deletion(
                user_id=user_id,
                user_message=user_message,
                store=self.store
            )

            result["deletion"] = deletion

            if deletion["status"] == "failed":

                result["reason"] = (
                    "Deletion classification or execution failed."
                )

                return result

            if deletion["status"] != "no_deletion":

                result["status"] = "deletion_processed"
                result["reason"] = deletion["reason"]

                return result

            # 3. Respect memory settings

            if not memory_enabled:

                result["status"] = "disabled"
                result["reason"] = "Memory is disabled."

                return result

            # 4. Extract memory candidates

            extraction = extract_memories(user_message)

            if extraction["status"] != "completed":

                result["reason"] = "Memory extraction failed."

                return result

            candidates = extraction["memories"]

            result["extracted_count"] = len(candidates)

            # 5. Validate all candidates before writing

            seen = set()

            for candidate in candidates:

                if not validate_memory_candidate(
                    candidate,
                    user_message
                ):

                    result["reason"] = (
                        "Memory candidate validation failed."
                    )

                    return result

                identity = (
                    candidate["category"],
                    canonicalize_key(
                        candidate["category"],
                        candidate["key"]
                    )
                )

                if identity in seen:

                    result["reason"] = (
                        "Duplicate canonical memory identities."
                    )

                    return result

                seen.add(identity)

            # 6. Apply governed persistence

            for candidate in candidates:

                persistence = persist_governed_memory(
                    user_id=user_id,
                    incoming_memory=candidate,
                    user_message=user_message,
                    thread_id=thread_id,
                    message_id=message_id,
                    store=self.store,
                    memory_enabled=memory_enabled
                )

                result["persistence"].append(persistence)

            # 7. Summarize processing outcome

            has_errors = any(
                item["operation"] == "FAILED"
                for item in result["persistence"]
            )

            result["status"] = (
                "completed_with_errors"
                if has_errors
                else "completed"
            )

            result["reason"] = (
                "Memory processing completed with errors."
                if has_errors
                else "Memory processing completed."
            )

            return result

        except Exception as exc:

            print(
                "Memory processing failed: "
                f"{type(exc).__name__}"
            )

            result["reason"] = (
                "Memory processing could not be completed."
            )

            return result

    @trace_operation("memory_retrieval")
    def retrieve_memories(
        self,
        user_id: str,
        memory_enabled: bool = True
    ) -> list[RetrievedMemory]:
        """Return approved, active user records ordered by newest update first.

        Paginate the store and exclude incorrect namespaces, expired or archived
        records, denied/restricted content, and malformed lifecycle metadata.
        Invalid arguments and store failures propagate; disabled retrieval is empty.
        """
        self.validate_user(user_id)

        if not isinstance(memory_enabled, bool):

            raise ValueError("Invalid memory setting.")

        if not memory_enabled:

            return []

        memories = []
        offset = 0
        page_size = 100

        current_time = datetime.now(timezone.utc)

        while True:

            items = self.store.search(
                (user_id,),
                limit=page_size,
                offset=offset
            )

            for item in items:

                # Enforce exact namespace ownership

                if (
                    len(item.namespace) != 2
                    or item.namespace[0] != user_id
                ):

                    continue

                record = item.value

                # Exclude unauthorized and legacy records

                if record.get(
                    "governance_decision"
                ) != "ALLOW":

                    continue

                # Exclude restricted or denied records

                sensitivity = record.get("sensitivity")
                consent = record.get("consent")

                if sensitivity not in (
                    "low", "moderate", "high"
                ):

                    continue

                if consent not in (
                    "explicit", "implicit"
                ):

                    continue

                if (
                    sensitivity == "high"
                    and consent != "explicit"
                ):

                    continue

                # Exclude expired and archived memories

                try:

                    if not is_memory_retrievable(
                        record,
                        current_time
                    ):

                        continue

                    updated_at = datetime.fromisoformat(
                        record["updated_at"]
                    )

                    if updated_at.utcoffset() is None:

                        continue

                    value = record["value"]
                    version = record["version"]

                    if (
                        not isinstance(value, str)
                        or not value.strip()
                        or type(version) is not int
                        or version < 1
                    ):

                        continue

                except (KeyError, TypeError, ValueError):

                    continue

                memories.append({
                    "category": item.namespace[1],
                    "key": item.key,
                    "value": value,
                    "version": version,
                    "updated_at": record["updated_at"]
                })

            if len(items) < page_size:

                break

            offset += len(items)

        # Most recently updated memories first

        memories.sort(
            key=lambda item: datetime.fromisoformat(
                item["updated_at"]
            ),
            reverse=True
        )

        return memories

    @trace_operation("memory_context")
    def build_memory_context(
        self,
        user_id: str,
        memory_enabled: bool = True,
        max_memories: int = 10,
        max_tokens: int = 500
    ) -> str:
        """Serialize a recency-selected context within count and token limits.

        Oversized records are skipped rather than truncated, allowing smaller
        records later in the list to fit. Return a JSON list, including ``[]``
        when empty; raise ValueError for invalid limits or an unusable budget.
        """
        for value in (max_memories, max_tokens):

            if type(value) is not int or value < 1:

                raise ValueError(
                    "Memory limits must be positive integers."
                )

        memories = self.retrieve_memories(
            user_id=user_id,
            memory_enabled=memory_enabled
        )

        selected = []

        def serialize(items):

            return json.dumps(
                items,
                ensure_ascii=False,
                separators=(",", ":")
            )

        if count_tokens(serialize([])) > max_tokens:

            raise ValueError(
                "Token budget cannot fit empty memory context."
            )

        for memory in memories:

            if len(selected) >= max_memories:

                break

            candidate = {
                "category": memory["category"],
                "key": memory["key"],
                "value": memory["value"]
            }

            proposed = selected + [candidate]

            if count_tokens(
                serialize(proposed)
            ) > max_tokens:

                continue

            selected.append(candidate)

        return serialize(selected)
