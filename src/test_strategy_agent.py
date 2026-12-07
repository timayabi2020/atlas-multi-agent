import json
import unittest
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import TypeAdapter

from analyst_agent import AnalysisResult
from research_agent import ResearchResult
from strategy_agent import (
    SYSTEM_PROMPT,
    StrategyContent,
    StrategyResult,
    run_strategy,
)


class RunStrategyTests(unittest.TestCase):
    def setUp(self):
        self.research: ResearchResult = {
            "summary": "A reported development",
            "search_count": 1,
            "sources": ["https://example.com"],
            "evidence": [{
                "url": "https://example.com",
                "title": "Example",
                "snippet": "A reported development",
            }],
            "status": "completed",
        }
        self.analysis: AnalysisResult = {
            "key_insights": ["Reported fact: A reported development"],
            "business_implications": [],
            "opportunities": [],
            "risks": [],
            "evidence_gaps": ["Only a search snippet is available."],
            "status": "completed",
        }
        self.content: StrategyContent = {
            "strategic_recommendations": ["Validate the reported development."],
            "implementation_priorities": ["Gather primary evidence first."],
            "success_metrics": ["Track the number of verified claims."],
            "resource_considerations": ["Assign evidence review responsibilities."],
            "risk_mitigation": ["Avoid commitments until evidence is verified."],
        }

    def test_sends_upstream_results_and_returns_validated_strategy(self):
        with patch("strategy_agent.strategy_model") as model:
            model.invoke.return_value = self.content
            result = run_strategy("Test question", self.research, self.analysis)
        self.assertEqual(result, {**self.content, "status": "completed"})
        self.assertNotIn("error", result)
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertEqual(messages[0].content, SYSTEM_PROMPT)
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(
            messages[1].content,
            "Original research question: Test question\n\n"
            f"Research result:\n{json.dumps(self.research, indent=2)}\n\n"
            f"Analysis result:\n{json.dumps(self.analysis, indent=2)}",
        )

    def test_rejects_invalid_model_content(self):
        for response in (
            {**self.content, "success_metrics": "Not a list"},
            {},
        ):
            with self.subTest(response=response):
                with patch("strategy_agent.strategy_model") as model:
                    model.invoke.return_value = response
                    result = run_strategy("Test question", self.research, self.analysis)
                self.assertEqual(result["status"], "failed")
                self.assertIn("success_metrics", result["error"])
                self.assertEqual(result["strategic_recommendations"], [])

    def test_missing_evidence_skips_model(self):
        self.research["evidence"] = []
        with patch("strategy_agent.strategy_model") as model:
            result = run_strategy("Test question", self.research, self.analysis)
        model.invoke.assert_not_called()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "No research evidence was supplied.")

    def test_api_and_parsing_errors_return_logged_failures(self):
        errors = [
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException("Invalid strategy JSON"),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                with (
                    patch("strategy_agent.strategy_model") as model,
                    patch("builtins.print") as print_message,
                ):
                    model.invoke.side_effect = error
                    result = run_strategy("Test question", self.research, self.analysis)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["error"], str(error))
                print_message.assert_called_once_with(f"Strategy failed: {error}")
                for category in self.content:
                    self.assertEqual(result[category], [])

    def test_research_with_search_errors_can_still_produce_strategy(self):
        self.research["status"] = "completed_with_search_errors"
        with patch("strategy_agent.strategy_model") as model:
            model.invoke.return_value = self.content
            result = run_strategy("Test question", self.research, self.analysis)
        model.invoke.assert_called_once()
        self.assertEqual(result, {**self.content, "status": "completed"})

    def test_failed_upstream_results_skip_model_and_match_result_schema(self):
        for failed_stage in ("research", "analysis"):
            with self.subTest(stage=failed_stage):
                research = self.research.copy()
                analysis = self.analysis.copy()
                if failed_stage == "research":
                    research["status"] = "failed"
                else:
                    analysis["status"] = "failed"
                with patch("strategy_agent.strategy_model") as model:
                    result = run_strategy("Test question", research, analysis)
                model.invoke.assert_not_called()
                self.assertEqual(result["status"], "failed")
                self.assertTrue(result["error"])
                self.assertEqual(
                    TypeAdapter(StrategyResult).validate_python(result, strict=True),
                    result,
                )


if __name__ == "__main__":
    unittest.main()
