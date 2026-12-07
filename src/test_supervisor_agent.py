import json
import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from supervisor_agent import (
    SYSTEM_PROMPT,
    SupervisorDecision,
    WorkflowContext,
    run_supervisor,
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
        decision: SupervisorDecision = {
            "next_agent": "research",
            "reason": "Research has not run yet.",
        }
        with patch("supervisor_agent.supervisor_model") as model:
            model.invoke.return_value = decision
            result = run_supervisor(self.context)
        self.assertEqual(result, decision)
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
                with patch("supervisor_agent.supervisor_model") as model:
                    model.invoke.return_value = response
                    with self.assertRaises(ValidationError):
                        run_supervisor(self.context)

    def test_rejects_empty_reason(self):
        for reason in ("", " \n\t"):
            with self.subTest(reason=reason):
                with patch("supervisor_agent.supervisor_model") as model:
                    model.invoke.return_value = {"next_agent": "research", "reason": reason}
                    with self.assertRaisesRegex(ValueError, "reason must not be empty"):
                        run_supervisor(self.context)


if __name__ == "__main__":
    unittest.main()
