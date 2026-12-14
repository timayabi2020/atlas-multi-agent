import json
import unittest
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage

from analyst_agent import AnalysisContent, SYSTEM_PROMPT, run_analysis
from research_agent import ResearchResult


class RunAnalysisTests(unittest.TestCase):
    def test_sends_research_and_returns_structured_analysis(self):
        research: ResearchResult = {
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
        analysis: AnalysisContent = {
            "key_insights": ["Reported fact: A reported development"],
            "business_implications": [],
            "opportunities": [],
            "risks": [],
            "evidence_gaps": ["Only a search snippet is available."],
        }
        with patch("analyst_agent.analysis_model") as model:
            model.invoke.return_value = analysis
            result = run_analysis("Test question", research)
        self.assertEqual(result, {**analysis, "status": "completed"})
        self.assertNotIn("error", result)
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertEqual(messages[0].content, SYSTEM_PROMPT)
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(
            messages[1].content,
            "Original research question: Test question\n\n"
            "Analyze this research result:\n" + json.dumps(research, indent=2),
        )

    def test_rejects_output_with_invalid_category_type(self):
        research: ResearchResult = {
            "summary": "Report",
            "search_count": 1,
            "sources": [],
            "evidence": [{
                "url": "https://example.com",
                "title": "Example",
                "snippet": "Evidence",
            }],
            "status": "completed",
        }
        with patch("analyst_agent.analysis_model") as model:
            model.invoke.return_value = {
                "key_insights": "Not a list",
                "business_implications": [],
                "opportunities": [],
                "risks": [],
                "evidence_gaps": [],
            }
            result = run_analysis("Test question", research)
        self.assertEqual(result["status"], "failed")
        self.assertIn("key_insights", result["error"])
        self.assertEqual(result["key_insights"], [])

    def test_rejects_nested_implications_and_missing_categories(self):
        research: ResearchResult = {
            "summary": "Report",
            "search_count": 1,
            "sources": ["https://example.com"],
            "evidence": [{
                "url": "https://example.com",
                "title": "Example",
                "snippet": "Evidence",
            }],
            "status": "completed",
        }
        with patch("analyst_agent.analysis_model") as model:
            model.invoke.return_value = {
                "key_insights": ["Reported fact: Evidence"],
                "business_implications": [["An implication", "A different category"]],
            }
            result = run_analysis("Test question", research)
        self.assertEqual(result["status"], "failed")
        for field in ("business_implications.0", "opportunities", "risks", "evidence_gaps"):
            self.assertIn(field, result["error"])
        self.assertEqual(result["business_implications"], [])

    def test_unsuitable_research_skips_model(self):
        for status in ("failed", "insufficient_evidence", "completed"):
            with self.subTest(status=status):
                research: ResearchResult = {
                    "summary": "No usable evidence",
                    "search_count": 1,
                    "sources": [],
                    "evidence": [],
                    "status": status,
                }
                with patch("analyst_agent.analysis_model") as model:
                    result = run_analysis("Test question", research)
                model.invoke.assert_not_called()
                self.assertEqual(result["status"], "failed")
                self.assertTrue(result["error"])

    def test_api_and_parsing_failures_return_failed_results(self):
        research: ResearchResult = {
            "summary": "Partial report",
            "search_count": 2,
            "sources": ["https://example.com"],
            "evidence": [{
                "url": "https://example.com",
                "title": "Example",
                "snippet": "Evidence",
            }],
            "status": "completed_with_search_errors",
        }
        errors = [
            APIConnectionError(request=httpx.Request("POST", "https://example.com")),
            OutputParserException("Invalid JSON"),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                with patch("analyst_agent.analysis_model") as model:
                    model.invoke.side_effect = error
                    result = run_analysis("Test question", research)
                model.invoke.assert_called_once()
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["error"], str(error))
                for category in (
                    "key_insights", "business_implications",
                    "opportunities", "risks", "evidence_gaps",
                ):
                    self.assertEqual(result[category], [])

    def test_partial_research_can_produce_completed_analysis(self):
        research: ResearchResult = {
            "summary": "Partial report",
            "search_count": 2,
            "sources": ["https://example.com"],
            "evidence": [{
                "url": "https://example.com",
                "title": "Example",
                "snippet": "Evidence",
            }],
            "status": "completed_with_search_errors",
        }
        analysis: AnalysisContent = {
            "key_insights": [],
            "business_implications": [],
            "opportunities": [],
            "risks": [],
            "evidence_gaps": ["Search errors limited the research."],
        }
        with patch("analyst_agent.analysis_model") as model:
            model.invoke.return_value = analysis
            result = run_analysis("Test question", research)
        self.assertEqual(result, {**analysis, "status": "completed"})


if __name__ == "__main__":
    unittest.main()
