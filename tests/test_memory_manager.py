
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

from memory_manager import MemoryManager
from token_utils import count_tokens


def create_candidate(value="Python"):

    return {
        "category": "preferences",
        "key": "programming_language",
        "value": value,
        "evidence": f"I prefer {value}.",
        "reason": "Durable programming preference."
    }


def deletion_response(status="no_deletion"):

    return {
        "status": status,
        "intent": (
            "no_deletion"
            if status == "no_deletion"
            else "delete_single"
        ),
        "category": None,
        "key": None,
        "deleted_count": int(status == "deleted"),
        "reason": "Test deletion response."
    }


def governance_response():

    return {
        "status": "completed",
        "decision": "ALLOW",
        "sensitivity": "low",
        "consent": "explicit",
        "reason": "Authorized preference."
    }


def run_tests():

    store = InMemoryStore()
    manager = MemoryManager(store)

    namespace = ("tim", "preferences")
    key = "programming_language"

    def process(
        value="Python",
        user_id="tim",
        memory_enabled=True,
        thread_id=None
    ):

        return manager.process_message(
            user_id=user_id,
            user_message=f"I prefer {value}.",
            thread_id=(
                thread_id
                if thread_id is not None
                else f"{user_id}:session-001"
            ),
            message_id="message-001",
            memory_enabled=memory_enabled
        )

    with (
        patch(
            "memory_manager.process_memory_deletion"
        ) as deletion,

        patch(
            "memory_manager.extract_memories"
        ) as extraction,

        patch(
            "governed_memory_persistence."
            "govern_memory_candidate"
        ) as governance
    ):

        deletion.return_value = deletion_response()

        extraction.return_value = {
            "status": "completed",
            "memories": [create_candidate()]
        }

        governance.return_value = governance_response()

        # Experiment 1: Complete memory processing

        result = process()

        assert result["status"] == "completed", result
        assert result["extracted_count"] == 1

        assert (
            result["persistence"][0]["operation"]
            == "CREATE"
        ), result

        assert store.get(namespace, key) is not None

        print("Experiment 1: Memory processing PASSED")

        # Experiment 2: Memory retrieval

        memories = manager.retrieve_memories("tim")

        assert len(memories) == 1
        assert memories[0]["value"] == "Python"

        print("Experiment 2: Memory retrieval PASSED")

        # Experiment 3: User isolation

        extraction.return_value = {
            "status": "completed",
            "memories": [create_candidate("Rust")]
        }

        result = process(
            value="Rust",
            user_id="alex"
        )

        assert result["status"] == "completed"
        assert manager.retrieve_memories("alex")[0][
            "value"
        ] == "Rust"

        assert manager.retrieve_memories("tim")[0][
            "value"
        ] == "Python"

        print("Experiment 3: User isolation PASSED")

        # Experiment 4: Memory context construction

        context = manager.build_memory_context("tim")
        decoded = json.loads(context)

        assert len(decoded) == 1

        assert decoded[0] == {
            "category": "preferences",
            "key": "programming_language",
            "value": "Python"
        }

        print("Experiment 4: Context construction PASSED")

        # Experiment 5: Context token budget

        context = manager.build_memory_context(
            "tim",
            max_tokens=5
        )

        assert count_tokens(context) <= 5
        assert json.loads(context) == []

        print("Experiment 5: Context token budget PASSED")

        # Experiment 6: Memory disabled

        extraction.reset_mock()
        governance.reset_mock()

        result = process(memory_enabled=False)

        assert result["status"] == "disabled"

        extraction.assert_not_called()
        governance.assert_not_called()

        assert manager.retrieve_memories(
            "tim",
            memory_enabled=False
        ) == []

        assert manager.build_memory_context(
            "tim",
            memory_enabled=False
        ) == "[]"

        print("Experiment 6: Memory disabled PASSED")

        # Experiment 7: Deletion skips extraction

        deletion.return_value = deletion_response(
            "deleted"
        )

        extraction.reset_mock()

        result = process()

        assert result["status"] == "deletion_processed"
        assert result["persistence"] == []

        extraction.assert_not_called()

        print("Experiment 7: Deletion routing PASSED")

        # Experiment 8: Ambiguous deletion

        deletion.return_value = deletion_response(
            "clarification_required"
        )

        result = process()

        assert result["status"] == "deletion_processed"

        assert (
            result["deletion"]["status"]
            == "clarification_required"
        )

        extraction.assert_not_called()

        print("Experiment 8: Ambiguous deletion PASSED")

        # Experiment 9: Failed deletion classification

        deletion.return_value = deletion_response(
            "failed"
        )

        result = process()

        assert result["status"] == "failed"
        extraction.assert_not_called()

        print("Experiment 9: Failed deletion PASSED")

        # Experiment 10: Extraction failure

        deletion.return_value = deletion_response()

        extraction.return_value = {
            "status": "failed",
            "memories": []
        }

        governance.reset_mock()

        result = process()

        assert result["status"] == "failed"
        governance.assert_not_called()

        print("Experiment 10: Extraction failure PASSED")

        # Experiment 11: No durable memories extracted

        extraction.return_value = {
            "status": "completed",
            "memories": []
        }

        result = process()

        assert result["status"] == "completed"
        assert result["extracted_count"] == 0
        assert result["persistence"] == []

        print("Experiment 11: Empty extraction PASSED")

        # Experiment 12: Unauthorized thread

        deletion.reset_mock()

        result = process(
            thread_id="alex:session-001"
        )

        assert result["status"] == "failed"
        deletion.assert_not_called()

        print("Experiment 12: Thread ownership PASSED")

        # Experiment 13: Expired memory exclusion

        original = store.get(namespace, key).value

        expired = {
            **original,
            "expires_at": (
                datetime.now(timezone.utc)
                - timedelta(days=1)
            ).isoformat()
        }

        store.put(namespace, key, expired)

        assert manager.retrieve_memories("tim") == []

        print("Experiment 13: Expired memory PASSED")

        # Experiment 14: Archived memory exclusion

        archived = {
            **original,
            "status": "archived"
        }

        store.put(namespace, key, archived)

        assert manager.retrieve_memories("tim") == []

        print("Experiment 14: Archived memory PASSED")

        # Experiment 15: Unauthorized memory exclusion

        unauthorized = {
            **original,
            "governance_decision": "DENY"
        }

        store.put(namespace, key, unauthorized)

        assert manager.retrieve_memories("tim") == []

        print("Experiment 15: Unauthorized memory PASSED")

        # Experiment 16: Legacy memory exclusion

        store.put(
            namespace,
            key,
            {"value": "Python"}
        )

        assert manager.retrieve_memories("tim") == []

        print("Experiment 16: Legacy memory PASSED")

        # Experiment 17: Maximum context records

        store.put(namespace, key, original)

        store.put(
            ("tim", "projects"),
            "current_project",
            {
                **original,
                "value": "Atlas"
            }
        )

        context = manager.build_memory_context(
            "tim",
            max_memories=1
        )

        assert len(json.loads(context)) == 1

        print("Experiment 17: Context record limit PASSED")

        # Experiment 18: Invalid candidate evidence

        invalid = {
            **create_candidate(),
            "evidence": "This was never stated."
        }

        extraction.return_value = {
            "status": "completed",
            "memories": [invalid]
        }

        governance.reset_mock()

        result = process()

        assert result["status"] == "failed"
        governance.assert_not_called()

        print("Experiment 18: Candidate validation PASSED")

    print("\nAll 18 Memory Manager experiments passed.")


if __name__ == "__main__":
    run_tests()
