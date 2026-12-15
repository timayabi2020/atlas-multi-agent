import json
import unittest
from copy import deepcopy
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import TypeAdapter

from analyst_agent import AnalysisResult
from research_agent import ResearchResult
from strategy_agent import (
    MAX_OUTPUT_TOKENS,
    MAX_REQUEST_TOKENS,
    SYSTEM_PROMPT,
    Recommendation,
    StrategyContent,
    StrategyResult,
    run_strategy,
)
from token_utils import estimate_request_tokens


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
        self.recommendation: Recommendation = {
            "title": "Validate the reported development",
            "description": "Review primary evidence before committing resources.",
            "rationale": "The research currently contains only a search snippet.",
            "priority": "high",
            "time_horizon": "short_term",
            "success_metrics": ["Track the number of verified claims."],
            "risks": ["The reported development may not be substantiated."],
            "supporting_sources": ["https://example.com"],
        }
        self.content: StrategyContent = {
            "executive_summary": "Validate the evidence before making commitments.",
            "recommendations": [self.recommendation],
            "implementation_considerations": ["Assign evidence review responsibilities."],
            "assumptions": ["Primary evidence can be obtained."],
            "limitations": ["Only search snippets are available."],
        }

    def test_sends_upstream_results_and_returns_validated_strategy(self):
        with patch("strategy_agent.strategy_model") as model:
            model.invoke.return_value = self.content
            result = run_strategy("Test question", self.research, self.analysis)
        self.assertEqual(result, {
            **self.content, "status": "completed", "supplied_source_urls": self.research["sources"],
        })
        self.assertNotIn("error", result)
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertEqual(messages[0].content, SYSTEM_PROMPT)
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(
            json.loads(messages[1].content),
            {
                "query": "Test question",
                "user_memory": [],
                "evidence": self.research["evidence"],
                "analysis": {key: value for key, value in self.analysis.items() if key != "status"},
            },
        )

    def test_provider_request_enforces_the_complete_strategy_schema(self):
        with patch("strategy_agent.strategy_llm.client") as client, patch("builtins.print"):
            client.create.return_value = {
                "choices": [{
                    "message": {"role": "assistant", "content": json.dumps(self.content)},
                    "finish_reason": "stop",
                }],
                "model": "test-model",
                "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200},
            }
            result = run_strategy("Test question", self.research, self.analysis)

        self.assertEqual(result["status"], "completed")
        client.create.assert_called_once()
        request = client.create.call_args.kwargs
        response_format = request["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"].get("strict"))
        schema = response_format["json_schema"]["schema"]
        self.assertEqual(set(schema["required"]), set(self.content))
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(request["max_tokens"], MAX_OUTPUT_TOKENS)

    def test_reduces_oversized_evidence_without_mutating_upstream_results(self):
        self.research["evidence"][0]["snippet"] = "Unverified research evidence. " * 10000
        original_research = deepcopy(self.research)
        original_analysis = deepcopy(self.analysis)
        with patch("strategy_agent.strategy_model") as model, patch("builtins.print"):
            model.invoke.return_value = self.content
            result = run_strategy("Test question", self.research, self.analysis)
        self.assertEqual(result["status"], "completed")
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        context = json.loads(messages[1].content)
        self.assertTrue(context["evidence"][0]["snippet"].endswith(" [truncated]"))
        self.assertLessEqual(
            estimate_request_tokens(messages, TypeAdapter(StrategyContent).json_schema(), MAX_OUTPUT_TOKENS),
            MAX_REQUEST_TOKENS,
        )
        self.assertEqual(self.research, original_research)
        self.assertEqual(self.analysis, original_analysis)

    def test_unreducible_request_fails_before_invoking_model(self):
        with patch("strategy_agent.strategy_model") as model, patch("builtins.print"):
            result = run_strategy("Question " * 10000, self.research, self.analysis)
        self.assertEqual(result["status"], "failed")
        self.assertIn("exceeds token budget", result["error"])
        model.invoke.assert_not_called()

    def test_rejects_invalid_model_content(self):
        for field, response in (
            ("executive_summary", {**self.content, "executive_summary": []}),
            ("recommendations", {**self.content, "recommendations": ["Not an object"]}),
            ("priority", {**self.content, "recommendations": [
                {**self.recommendation, "priority": "urgent"}
            ]}),
            ("time_horizon", {**self.content, "recommendations": [
                {**self.recommendation, "time_horizon": "tomorrow"}
            ]}),
            ("success_metrics", {**self.content, "recommendations": [
                {**self.recommendation, "success_metrics": "Not a list"}
            ]}),
            ("supporting_sources", {**self.content, "recommendations": [
                {**self.recommendation, "supporting_sources": [123]}
            ]}),
            ("title", {**self.content, "recommendations": [
                {key: value for key, value in self.recommendation.items() if key != "title"}
            ]}),
            ("executive_summary", {}),
            *(
                (field, {key: value for key, value in self.content.items() if key != field})
                for field in ("implementation_considerations", "assumptions", "limitations")
            ),
        ):
            with self.subTest(response=response):
                with patch("strategy_agent.strategy_model") as model:
                    model.invoke.return_value = response
                    result = run_strategy("Test question", self.research, self.analysis)
                self.assertEqual(result["status"], "failed")
                self.assertIn(field, result["error"])
                self.assertEqual(result["recommendations"], [])
                TypeAdapter(StrategyResult).validate_python(result, strict=True)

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
                print_message.assert_any_call(f"Strategy failed: {error}")
                for category, value in self.content.items():
                    self.assertEqual(result[category], "" if isinstance(value, str) else [])

    def test_research_with_search_errors_can_still_produce_strategy(self):
        self.research["status"] = "completed_with_search_errors"
        with patch("strategy_agent.strategy_model") as model:
            model.invoke.return_value = self.content
            result = run_strategy("Test question", self.research, self.analysis)
        model.invoke.assert_called_once()
        self.assertEqual(result, {
            **self.content, "status": "completed", "supplied_source_urls": self.research["sources"],
        })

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
