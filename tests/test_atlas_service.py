
import json

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from atlas_service import run_atlas

from main import build_workflow

from memory_manager import MemoryManager

from memory_storage import (
    open_memory_store,
    open_checkpointer
)

from supervisor_agent import deterministic_fallback

from test_critic_agent import (
    create_research,
    create_strategy,
    SOURCE_URL
)


def create_candidate(value="Python"):

    return {
        "category": "preferences",
        "key": "programming_language",
        "value": value,
        "evidence": f"I prefer {value}.",
        "reason": "Durable programming preference."
    }


def create_analysis():

    return {
        "status": "completed",
        "key_insights": ["AI adoption is increasing."],
        "business_implications": ["Evaluate automation."],
        "opportunities": ["Customer support automation."],
        "risks": ["Incorrect AI responses."],
        "evidence_gaps": []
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


def governance_response(decision="ALLOW"):

    return {
        "status": "completed",
        "decision": decision,
        "sensitivity": "low",
        "consent": "explicit",
        "reason": "Test governance decision."
    }


def run_tests():

    research = create_research()
    analysis = create_analysis()
    strategy = create_strategy()

    strategy["supplied_source_urls"] = [
        SOURCE_URL
    ]

    with TemporaryDirectory() as directory:

        with (
            patch(
                "memory_storage.DATA_DIR",
                Path(directory)
            ),

            patch(
                "memory_manager.process_memory_deletion"
            ) as deletion_mock,

            patch(
                "memory_manager.extract_memories"
            ) as extraction_mock,

            patch(
                "governed_memory_persistence."
                "govern_memory_candidate"
            ) as governance_mock,

            patch(
                "main.run_supervisor",
                side_effect=deterministic_fallback
            ),

            patch(
                "main.run_research",
                return_value=research
            ) as research_mock,

            patch(
                "main.run_analysis",
                return_value=analysis
            ) as analysis_mock,

            patch(
                "main.run_strategy",
                return_value=strategy
            ) as strategy_mock
        ):

            deletion_mock.return_value = (
                deletion_response()
            )

            extraction_mock.return_value = {
                "status": "completed",
                "memories": [create_candidate()]
            }

            governance_mock.return_value = (
                governance_response()
            )

            # Experiment 1: Memory-only request

            result = run_atlas(
                query="I prefer Python.",
                user_id="tim",
                thread_id="tim:session-001",
                request_mode="memory"
            )

            assert result["status"] == (
                "memory_processed"
            ), result

            assert result["workflow"] is None

            assert (
                result["memory"]["persistence"][0]
                ["operation"] == "CREATE"
            )

            research_mock.assert_not_called()
            analysis_mock.assert_not_called()
            strategy_mock.assert_not_called()

            print(
                "Experiment 1: Memory-only request PASSED"
            )

            # Experiment 2: Durable governed memory

            with open_memory_store() as store:

                manager = MemoryManager(store)

                memories = manager.retrieve_memories(
                    "tim"
                )

                assert len(memories) == 1
                assert memories[0]["value"] == "Python"
                assert memories[0]["version"] == 1

            print(
                "Experiment 2: Durable memory PASSED"
            )

            # Experiment 3: Complete intelligence workflow

            extraction_mock.return_value = {
                "status": "completed",
                "memories": []
            }

            deletion_mock.reset_mock()
            extraction_mock.reset_mock()
            governance_mock.reset_mock()

            result = run_atlas(
                query="Develop an AI strategy.",
                user_id="tim",
                thread_id="tim:session-001",
                objective="strategy"
            )

            assert result["status"] == (
                "completed"
            ), result

            assert result["memory_count"] == 1
            assert result["memory"] is None

            deletion_mock.assert_not_called()
            extraction_mock.assert_not_called()
            governance_mock.assert_not_called()

            assert (
                result["workflow"]["critic"]["status"]
                == "passed"
            )

            print(
                "Experiment 3: Complete workflow PASSED"
            )

            # Experiment 4: Memory injection into analysis and strategy

            context = result["workflow"][
                "memory_context"
            ]

            decoded = json.loads(context)

            assert decoded[0]["value"] == "Python"

            research_mock.assert_called_once_with(
                "Develop an AI strategy."
            )

            for agent_mock in (
                analysis_mock,
                strategy_mock
            ):

                supplied_context = (
                    agent_mock.call_args.kwargs[
                        "memory_context"
                    ]
                )

                assert supplied_context == context

            print(
                "Experiment 4: Memory injection PASSED"
            )

            # Experiment 5: Persistent checkpoint recovery

            checkpoint_config = {
                "configurable": {
                    "thread_id": (
                        f"{result['thread_id']}:"
                        f"{result['execution_id']}"
                    )
                }
            }

            first_execution_id = result["execution_id"]

            with open_checkpointer() as checkpointer:

                app = build_workflow(
                    checkpointer=checkpointer
                )

                snapshot = app.get_state(
                    checkpoint_config
                )

                assert snapshot.values["query"] == (
                    "Develop an AI strategy."
                )

                assert (
                    snapshot.values["critic"]["status"]
                    == "passed"
                )

                assert snapshot.values[
                    "memory_context"
                ] == context

            print(
                "Experiment 5: Checkpoint recovery PASSED"
            )

            # Experiment 6: Fresh execution in same session

            with patch.object(
                MemoryManager,
                "build_memory_context"
            ) as build_memory_context:

                result = run_atlas(
                    query="Research AI governance.",
                    user_id="tim",
                    thread_id="tim:session-001",
                    objective="research"
                )

                build_memory_context.assert_not_called()

            assert result["status"] == "completed"
            assert result["memory"] is None
            assert result["memory_count"] == 0
            assert result["workflow"]["memory_context"] == "[]"

            assert (
                result["execution_id"]
                != first_execution_id
            )

            assert "research" in result["workflow"]
            assert "analysis" not in result["workflow"]
            assert "strategy" not in result["workflow"]
            assert "critic" not in result["workflow"]

            print(
                "Experiment 6: Execution isolation PASSED"
            )

            # Experiment 7: Cross-user isolation

            result = run_atlas(
                query="Develop an AI strategy.",
                user_id="alex",
                objective="strategy"
            )

            assert result["status"] == "completed"
            assert result["memory_count"] == 0

            assert (
                result["workflow"]["memory_context"]
                == "[]"
            )

            print(
                "Experiment 7: User isolation PASSED"
            )

            # Experiment 8: Memory-disabled execution

            deletion_mock.reset_mock()
            extraction_mock.reset_mock()
            governance_mock.reset_mock()

            result = run_atlas(
                query="Develop an AI strategy.",
                user_id="tim",
                memory_enabled=False
            )

            assert result["status"] == "completed"
            assert result["memory_count"] == 0
            assert result["memory"] is None

            assert (
                result["workflow"]["memory_context"]
                == "[]"
            )

            deletion_mock.assert_not_called()
            extraction_mock.assert_not_called()
            governance_mock.assert_not_called()

            print(
                "Experiment 8: Memory disabled PASSED"
            )

            # Experiment 9: Governance denial

            extraction_mock.return_value = {
                "status": "completed",
                "memories": [
                    create_candidate("Java")
                ]
            }

            governance_mock.return_value = (
                governance_response("DENY")
            )

            result = run_atlas(
                query="I prefer Java.",
                user_id="tim",
                request_mode="memory"
            )

            assert (
                result["memory"]["persistence"][0]
                ["operation"] == "DENIED"
            )

            with open_memory_store() as store:

                manager = MemoryManager(store)

                assert manager.retrieve_memories(
                    "tim"
                )[0]["value"] == "Python"

            print(
                "Experiment 9: Governance enforcement PASSED"
            )

            # Experiment 10: Memory retrieval failure degradation

            extraction_mock.reset_mock()

            with patch.object(
                MemoryManager,
                "build_memory_context",
                side_effect=RuntimeError("Simulated storage failure.")
            ):

                result = run_atlas(
                    query="Develop an AI strategy.",
                    user_id="tim"
                )

            assert result["status"] == (
                "completed_with_warnings"
            )

            assert result["memory_count"] == 0
            assert (
                "Memory retrieval failed. Continuing without stored memory."
                in result["warnings"]
            )
            extraction_mock.assert_not_called()

            assert (
                result["workflow"]["memory_context"]
                == "[]"
            )

            print(
                "Experiment 10: Graceful degradation PASSED"
            )

            # Experiment 11: Explicit memory-mode deletion routing

            research_mock.reset_mock()
            extraction_mock.reset_mock()

            deletion_mock.return_value = (
                deletion_response(
                    "clarification_required"
                )
            )

            result = run_atlas(
                query="Forget that.",
                user_id="tim",
                request_mode="memory"
            )

            assert result["status"] == (
                "memory_processed"
            )

            assert result["workflow"] is None

            research_mock.assert_not_called()
            extraction_mock.assert_not_called()

            print(
                "Experiment 11: Deletion routing PASSED"
            )

            # Experiment 12: Actual persistent deletion
            # Mock only the deletion intent classifier.

            from intelligent_memory_deletion import (
                process_memory_deletion
            )

            deletion_mock.side_effect = (
                process_memory_deletion
            )

            with patch(
                "intelligent_memory_deletion."
                "classify_deletion_intent"
            ) as classifier:

                classifier.return_value = {
                    "status": "completed",
                    "intent": "delete_single",
                    "category": "preferences",
                    "key": "programming_language",
                    "reason": "Explicit deletion request.",
                    "evidence": "Forget my preferred language."
                }

                result = run_atlas(
                    query="Forget my preferred language.",
                    user_id="tim",
                    request_mode="memory"
                )

            assert result["status"] == (
                "memory_processed"
            ), result

            assert (
                result["memory"]["deletion"]["status"]
                == "deleted"
            ), result

            with open_memory_store() as store:

                manager = MemoryManager(store)

                assert manager.retrieve_memories(
                    "tim"
                ) == []

            deletion_mock.side_effect = None

            print(
                "Experiment 12: Persistent deletion PASSED"
            )

            # Experiment 13: Failed research stops workflow

            deletion_mock.return_value = (
                deletion_response()
            )

            extraction_mock.return_value = {
                "status": "completed",
                "memories": []
            }

            failed_research = deepcopy(research)
            failed_research["status"] = "failed"

            research_mock.return_value = failed_research

            analysis_mock.reset_mock()
            strategy_mock.reset_mock()

            result = run_atlas(
                query="Develop an AI strategy.",
                user_id="tim"
            )

            assert result["status"] == "failed"

            analysis_mock.assert_not_called()
            strategy_mock.assert_not_called()

            print(
                "Experiment 13: Research failure PASSED"
            )

            # Experiment 14: Critic rejection

            research_mock.return_value = research

            invalid_strategy = deepcopy(strategy)

            invalid_strategy["recommendations"][0][
                "supporting_sources"
            ] = ["https://unknown-source.example"]

            strategy_mock.return_value = invalid_strategy

            result = run_atlas(
                query="Develop an AI strategy.",
                user_id="tim"
            )

            assert result["status"] == "failed"

            assert (
                result["workflow"]["critic"]["status"]
                == "failed"
            )

            print(
                "Experiment 14: Critic rejection PASSED"
            )

            # Experiment 15: Unauthorized thread

            research_mock.reset_mock()
            deletion_mock.reset_mock()

            result = run_atlas(
                query="Develop an AI strategy.",
                user_id="tim",
                thread_id="alex:session-001"
            )

            assert result["status"] == "failed"

            research_mock.assert_not_called()
            deletion_mock.assert_not_called()

            print(
                "Experiment 15: Thread ownership PASSED"
            )

    print(
        "\nAll 15 Atlas integration experiments passed."
    )


if __name__ == "__main__":
    run_tests()
