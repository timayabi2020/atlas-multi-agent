
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from langgraph.store.memory import InMemoryStore

from governed_memory_persistence import (
    persist_governed_memory
)


def candidate(value="Python"):

    return {
        "category": "preferences",
        "key": "preferred_language",
        "value": value,
        "evidence": f"I prefer {value}.",
        "reason": "Durable programming preference."
    }


def governance_response(decision="ALLOW"):

    return {
        "status": "completed",
        "sensitivity": "low",
        "consent": "explicit",
        "decision": decision,
        "reason": "Test governance decision."
    }


def run_tests():

    store = InMemoryStore()

    namespace = ("tim", "preferences")
    key = "programming_language"

    def persist(
        value="Python",
        user_id="tim",
        enabled=True,
        message_id="message-001"
    ):

        memory = candidate(value)

        return persist_governed_memory(
            user_id=user_id,
            incoming_memory=memory,
            user_message=memory["evidence"],
            thread_id=f"{user_id}:session-001",
            message_id=message_id,
            store=store,
            memory_enabled=enabled
        )

    def stored():

        item = store.get(namespace, key)

        return item.value if item else None

    with patch(
        "governed_memory_persistence."
        "govern_memory_candidate"
    ) as governance:

        governance.return_value = governance_response()

        # Experiment 1: Authorized creation

        result = persist()

        assert result["operation"] == "CREATE", result
        assert result["version"] == 1
        assert stored()["value"] == "Python"

        print("Experiment 1: Authorized creation PASSED")

        # Experiment 2: Canonicalization

        assert result["key"] == key

        assert store.get(
            namespace,
            "preferred_language"
        ) is None

        print("Experiment 2: Canonicalization PASSED")

        # Experiment 3: Metadata and retention

        record = stored()

        updated_at = datetime.fromisoformat(
            record["updated_at"]
        )

        expires_at = datetime.fromisoformat(
            record["expires_at"]
        )

        assert record["status"] == "active"
        assert record["version"] == 1
        assert record["sensitivity"] == "low"
        assert record["consent"] == "explicit"

        assert expires_at - updated_at == timedelta(
            days=365
        )

        print("Experiment 3: Metadata and retention PASSED")

        # Experiment 4: Duplicate memory

        original = deepcopy(stored())

        result = persist()

        assert result["operation"] == "NO_OP", result
        assert stored() == original

        print("Experiment 4: Duplicate memory PASSED")

        # Experiment 5: Governance denial

        governance.return_value = governance_response(
            "DENY"
        )

        result = persist("Java")

        assert result["operation"] == "DENIED"
        assert stored() == original

        print("Experiment 5: Governance denial PASSED")

        # Experiment 6: Additional consent required

        governance.return_value = governance_response(
            "REQUIRE_CONSENT"
        )

        result = persist("Java")

        assert result["operation"] == "REQUIRE_CONSENT"
        assert stored() == original

        print("Experiment 6: Consent enforcement PASSED")

        # Experiment 7: Memory disabled

        governance.reset_mock()

        result = persist("Java", enabled=False)

        assert result["operation"] == "DENIED"
        assert stored() == original

        governance.assert_not_called()

        print("Experiment 7: Memory disabled PASSED")

        # Experiment 8: Authorized correction

        governance.return_value = governance_response()

        with patch(
            "governed_memory_persistence.classify_conflict"
        ) as conflict:

            conflict.return_value = {
                "status": "completed",
                "classification": "confirmed_change",
                "reason": "User changed preference."
            }

            result = persist(
                "Java",
                message_id="message-002"
            )

        assert result["operation"] == "UPDATE", result
        assert stored()["value"] == "Java"
        assert stored()["version"] == 2

        assert (
            stored()["created_at"]
            == original["created_at"]
        )

        assert stored()["message_id"] == "message-002"

        print("Experiment 8: Authorized correction PASSED")

        # Experiment 9: Tentative change

        original = deepcopy(stored())

        with patch(
            "governed_memory_persistence.classify_conflict"
        ) as conflict:

            conflict.return_value = {
                "status": "completed",
                "classification": "tentative_change",
                "reason": "Change is not confirmed."
            }

            result = persist("Rust")

        assert result["operation"] == "CONFLICT"
        assert stored() == original

        print("Experiment 9: Tentative change PASSED")

        # Experiment 10: Governance failure

        governance.return_value = {
            **governance_response("DENY"),
            "status": "failed"
        }

        result = persist("Rust")

        assert result["operation"] == "DENIED"
        assert stored() == original

        print("Experiment 10: Fail-closed governance PASSED")

        # Experiment 11: User isolation

        governance.return_value = governance_response()

        result = persist(
            "Rust",
            user_id="alex"
        )

        assert result["operation"] == "CREATE"

        alex = store.get(
            ("alex", "preferences"),
            key
        )

        assert alex.value["value"] == "Rust"
        assert stored()["value"] == "Java"

        print("Experiment 11: User isolation PASSED")

        # Experiment 12: Expired memory protection

        expired_record = {
            **stored(),
            "expires_at": (
                datetime.now(timezone.utc)
                - timedelta(days=1)
            ).isoformat()
        }

        store.put(
            namespace,
            key,
            expired_record
        )

        result = persist("Python")

        assert result["operation"] == "CONFLICT"
        assert stored() == expired_record

        print("Experiment 12: Expired memory protection PASSED")

    print("\nAll 12 governed persistence experiments passed.")


if __name__ == "__main__":
    run_tests()
