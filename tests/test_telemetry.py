import json
import unittest
from unittest.mock import patch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from langgraph.store.memory import InMemoryStore

from analyst_agent import run_analysis
from critic_agent import run_critic
from governed_memory_persistence import persist_governed_memory
from memory_manager import MemoryManager
from strategy_agent import run_strategy
from supervisor_agent import run_supervisor
from telemetry import resolve_status, telemetry_session
from test_critic_agent import create_research, create_strategy


class OperationTelemetryTests(unittest.TestCase):
    def test_nested_memory_status_is_only_used_for_memory_processed_results(self):
        cases = [
            ({"status": "completed"}, "completed"),
            ({"status": "failed"}, "failed"),
            ({"status": "completed", "memory": {"status": "disabled"}}, "completed"),
            (
                {"status": "memory_processed", "memory": {"status": "completed_with_errors"}},
                "completed_with_warnings",
            ),
            ({"status": "memory_processed", "memory": {"status": "disabled"}}, "skipped"),
            ({"status": "memory_processed", "memory": None}, "completed"),
        ]
        for result, expected in cases:
            with self.subTest(result=result):
                self.assertEqual(resolve_status(result), expected)

    def test_agent_entry_points_record_their_named_outcomes(self):
        context = {
            "query": "Test question", "objective": "research",
            "research_status": None, "analysis_status": None, "strategy_status": None,
        }
        with telemetry_session("agent-test") as collector, patch.dict(
            "os.environ", {"SUPERVISOR_MODE": "deterministic"}
        ), patch("builtins.print"):
            analysis = run_analysis("Test question", {"status": "failed"})
            strategy = run_strategy("Test question", {"status": "failed"}, {"status": "completed"})
            supervisor = run_supervisor(context)
            critic = run_critic(create_research(), create_strategy())

        self.assertEqual(analysis["status"], "failed")
        self.assertEqual(strategy["status"], "failed")
        self.assertEqual(supervisor["next_agent"], "research")
        self.assertEqual(critic["status"], "passed_with_warnings")
        events = collector.get_events()
        self.assertEqual(
            [(event["component"], event["status"]) for event in events],
            [("analysis", "failed"), ("strategy", "failed"),
             ("supervisor", "completed"), ("critic", "completed_with_warnings")],
        )
        self.assertTrue(all(event["execution_id"] == "agent-test" for event in events))

    def test_memory_methods_and_persistence_record_nested_spans_without_changing_results(self):
        manager = MemoryManager(InMemoryStore())
        candidate = {
            "category": "preferences", "key": "programming_language", "value": "Python",
            "evidence": "I prefer Python.", "reason": "Durable programming preference.",
        }
        with (
            telemetry_session("memory-test") as collector,
            patch("memory_manager.process_memory_deletion", return_value={
                "status": "no_deletion", "intent": "no_deletion", "category": None,
                "key": None, "deleted_count": 0, "reason": "No deletion requested.",
            }),
            patch("memory_manager.extract_memories", return_value={
                "status": "completed", "memories": [candidate],
            }),
            patch("governed_memory_persistence.govern_memory_candidate", return_value={
                "status": "completed", "decision": "ALLOW", "sensitivity": "low",
                "consent": "explicit", "reason": "Test governance decision.",
            }),
            patch("builtins.print"),
        ):
            result = manager.process_message(
                user_id="test-user", user_message=candidate["evidence"],
                thread_id="test-user:session", message_id="message-1",
            )
            context = manager.build_memory_context("test-user")

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["persistence"][0]["operation"], "CREATE")
        self.assertEqual(json.loads(context), [{
            "category": "preferences", "key": "programming_language", "value": "Python",
        }])
        events = collector.get_events()
        self.assertEqual(len(events), 4)
        spans = {event["component"]: event for event in events}
        self.assertEqual(
            spans["memory_persistence"]["parent_span_id"],
            spans["memory_processing"]["span_id"],
        )
        self.assertEqual(
            spans["memory_retrieval"]["parent_span_id"],
            spans["memory_context"]["span_id"],
        )
        self.assertIsNone(spans["memory_processing"]["parent_span_id"])
        self.assertIsNone(spans["memory_context"]["parent_span_id"])
        self.assertTrue(all(event["status"] == "completed" for event in events))
        self.assertNotIn("Python", json.dumps(events))
        self.assertNotIn("test-user", json.dumps(events))

    def test_failed_persistence_result_records_failure_without_changing_return_value(self):
        with telemetry_session("persistence-test") as collector:
            result = persist_governed_memory(
                user_id="test-user", incoming_memory={}, user_message="Test message",
                thread_id="test-user:session", message_id="message-1", store=InMemoryStore(),
            )
        self.assertEqual(result["operation"], "FAILED")
        event, = collector.get_events()
        self.assertEqual(event["component"], "memory_persistence")
        self.assertEqual(event["status"], "failed")
        self.assertIsNone(event["error_type"])

    def test_method_exception_propagates_and_does_not_leak_the_active_span(self):
        manager = MemoryManager(InMemoryStore())
        with telemetry_session("exception-test") as collector:
            with self.assertRaises(ValueError):
                manager.build_memory_context("test-user", max_tokens=0)
            self.assertEqual(manager.retrieve_memories("test-user"), [])
        failed, completed = collector.get_events()
        self.assertEqual(failed["component"], "memory_context")
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error_type"], "ValueError")
        self.assertEqual(completed["component"], "memory_retrieval")
        self.assertIsNone(completed["parent_span_id"])
        self.assertEqual(completed["status"], "completed")


if __name__ == "__main__":
    unittest.main()
