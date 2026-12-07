import json
import unittest
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from supervisor_agent import (
    SYSTEM_PROMPT,
    SupervisorProposal,
    WorkflowContext,
    deterministic_fallback,
    run_supervisor,
    validate_decision,
)


class RunSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.context: WorkflowContext = {
            "query": "Test question",
            "research_status": None,
            "analysis_status": None,
            "strategy_status": None,
        }

    def test_sends_context_and_returns_structured_decision(self):
        decision: SupervisorProposal = {
            "next_agent": "research",
            "reason": "Research has not run yet.",
        }
        with patch("supervisor_agent.supervisor_model") as model:
            model.invoke.return_value = decision
            result = run_supervisor(self.context)
        self.assertEqual(result, {**decision, "decision_source": "llm"})
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertEqual(messages[0].content, SYSTEM_PROMPT)
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(
            messages[1].content,
            "Propose the next action for this workflow context:\n"
            + json.dumps(self.context, indent=2),
        )

    def test_rejects_invalid_decision_shapes(self):
        for response in (
            {"next_agent": "supervisor", "reason": "Repeat"},
            {"next_agent": "research"},
            {"next_agent": "research", "reason": ["Not a string"]},
        ):
            with self.subTest(response=response):
                with (
                    patch("supervisor_agent.supervisor_model") as model,
                    patch("builtins.print") as print_message,
                ):
                    model.invoke.return_value = response
                    result = run_supervisor(self.context)
                self.assertEqual(result["next_agent"], "research")
                self.assertIn("Deterministic fallback", result["reason"])
                self.assertEqual(result["decision_source"], "fallback")
                print_message.assert_called_once()

    def test_rejects_empty_reason(self):
        for reason in ("", " \n\t"):
            with self.subTest(reason=reason):
                with (
                    patch("supervisor_agent.supervisor_model") as model,
                    patch("builtins.print") as print_message,
                ):
                    model.invoke.return_value = {"next_agent": "research", "reason": reason}
                    result = run_supervisor(self.context)
                self.assertEqual(result["next_agent"], "research")
                self.assertIn("empty reason", result["reason"])
                self.assertEqual(result["decision_source"], "guardrail")
                print_message.assert_called_once()

    def test_execution_rules_override_unsafe_proposals(self):
        cases: list[tuple[WorkflowContext, str]] = [
            (self.context, "research"),
            ({**self.context, "research_status": "completed"}, "analysis"),
            ({**self.context, "research_status": "completed_with_search_errors"}, "analysis"),
            ({**self.context, "research_status": "failed"}, "finish"),
            ({**self.context, "research_status": "insufficient_evidence"}, "finish"),
            ({**self.context, "research_status": "completed", "analysis_status": "failed"}, "finish"),
            ({**self.context, "research_status": "completed", "analysis_status": "completed"}, "strategy"),
            ({**self.context, "research_status": "completed", "analysis_status": "completed",
              "strategy_status": "failed"}, "finish"),
            ({**self.context, "research_status": "completed", "analysis_status": "completed",
              "strategy_status": "completed"}, "finish"),
        ]
        for context, expected in cases:
            with self.subTest(context=context):
                fallback = deterministic_fallback(context)
                self.assertEqual(fallback["next_agent"], expected)
                self.assertEqual(fallback["decision_source"], "fallback")
                for destination in ("research", "analysis", "strategy", "finish"):
                    decision: SupervisorProposal = {
                        "next_agent": destination,
                        "reason": "Model proposal",
                    }
                    with patch("builtins.print") as print_message:
                        result = validate_decision(context, decision)
                    if destination in (expected, "finish"):
                        self.assertEqual(result, {**decision, "decision_source": "llm"})
                        print_message.assert_not_called()
                    else:
                        self.assertEqual(result["next_agent"], expected)
                        self.assertIn("Deterministic override", result["reason"])
                        self.assertEqual(result["decision_source"], "guardrail")
                        print_message.assert_called_once()

    def test_early_finish_is_accepted_without_consulting_fallback(self):
        contexts: list[WorkflowContext] = [
            self.context,
            {**self.context, "research_status": "completed"},
            {**self.context, "research_status": "completed_with_search_errors"},
            {**self.context, "research_status": "completed", "analysis_status": "completed"},
        ]
        decision: SupervisorProposal = {
            "next_agent": "finish",
            "reason": "No further stage is needed for this query's scope.",
        }
        for context in contexts:
            with self.subTest(context=context):
                with (
                    patch("supervisor_agent.supervisor_model") as model,
                    patch("supervisor_agent.deterministic_fallback") as fallback,
                    patch("builtins.print") as print_message,
                ):
                    model.invoke.return_value = decision
                    result = run_supervisor(context)
                self.assertEqual(result, {**decision, "decision_source": "llm"})
                fallback.assert_not_called()
                print_message.assert_not_called()

    def test_downstream_failure_prevents_restarting_missing_stage(self):
        context: WorkflowContext = {**self.context, "analysis_status": "failed"}
        with patch("builtins.print"):
            result = validate_decision(
                context, {"next_agent": "research", "reason": "Start over"}
            )
        self.assertEqual(result["next_agent"], "finish")
        self.assertEqual(result["decision_source"], "guardrail")
        self.assertEqual(deterministic_fallback(context)["next_agent"], "finish")

    def test_model_errors_use_logged_deterministic_fallback(self):
        self.context["research_status"] = "completed"
        for error in (
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException("Invalid decision JSON"),
        ):
            with self.subTest(error=type(error).__name__):
                with (
                    patch("supervisor_agent.supervisor_model") as model,
                    patch("builtins.print") as print_message,
                ):
                    model.invoke.side_effect = error
                    result = run_supervisor(self.context)
                self.assertEqual(result["next_agent"], "analysis")
                self.assertIn(str(error), result["reason"])
                self.assertEqual(result["decision_source"], "fallback")
                print_message.assert_called_once()

    def test_run_supervisor_enforces_dependencies(self):
        with patch("supervisor_agent.supervisor_model") as model:
            model.invoke.return_value = {"next_agent": "strategy", "reason": "Skip ahead"}
            result = run_supervisor(self.context)
        self.assertEqual(result["next_agent"], "research")
        self.assertIn("Deterministic override", result["reason"])
        self.assertEqual(result["decision_source"], "guardrail")

    def test_model_cannot_assign_decision_source(self):
        for claimed_source in ("guardrail", "fallback"):
            with self.subTest(claimed_source=claimed_source):
                with patch("supervisor_agent.supervisor_model") as model:
                    model.invoke.return_value = {
                        "next_agent": "research",
                        "reason": "Research has not run yet.",
                        "decision_source": claimed_source,
                    }
                    result = run_supervisor(self.context)
                self.assertEqual(result["decision_source"], "llm")

    def test_invalid_context_is_not_sent_to_model(self):
        with patch("supervisor_agent.supervisor_model") as model:
            with self.assertRaises(ValidationError):
                run_supervisor({"query": "Missing statuses"})
        model.invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
