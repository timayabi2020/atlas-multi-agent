import json
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from research_agent import run_research


class RunResearchTests(unittest.TestCase):
    def run_with_search(self, search_result, report=None, report_error=None):
        response = AIMessage(
            content="",
            tool_calls=[
                {"name": "web_search", "args": {"query": "test"}, "id": "search-1"}
            ],
        )
        with (
            patch("research_agent.research_model") as research_model,
            patch("research_agent.web_search") as web_search,
            patch("research_agent.model") as model,
        ):
            research_model.invoke.return_value = response
            web_search.invoke.return_value = json.dumps(search_result)
            model.invoke.return_value = AIMessage(content=report or "Report")
            model.invoke.side_effect = report_error
            result = run_research("test", max_searches=1)
            if not result["evidence"]:
                model.invoke.assert_not_called()
            return result

    def test_completed_report_contains_deduplicated_evidence(self):
        first = {"url": "https://example.com", "title": "First", "snippet": "Old"}
        latest = {"url": "https://example.com", "title": "Latest", "snippet": "New"}
        result = self.run_with_search([first, latest])
        self.assertEqual(result, {
            "summary": "Report",
            "search_count": 1,
            "sources": ["https://example.com"],
            "evidence": [latest],
            "status": "completed",
        })

    def test_no_evidence_returns_empty_evidence(self):
        result = self.run_with_search([])
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["sources"], [])

    def test_report_failure_preserves_evidence(self):
        evidence = {"url": "https://example.com", "title": "Title", "snippet": "Text"}
        result = self.run_with_search([evidence], report_error=RuntimeError("Unavailable"))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "Unavailable")
        self.assertEqual(result["evidence"], [evidence])
        self.assertEqual(result["sources"], [evidence["url"]])

    def test_search_error_preserves_successful_evidence(self):
        evidence = {"url": "https://example.com", "title": "Title", "snippet": "Text"}
        response = AIMessage(content="", tool_calls=[
            {"name": "web_search", "args": {"query": "first"}, "id": "search-1"},
            {"name": "web_search", "args": {"query": "second"}, "id": "search-2"},
        ])
        with (
            patch("research_agent.research_model") as research_model,
            patch("research_agent.web_search") as web_search,
            patch("research_agent.model") as model,
        ):
            research_model.invoke.return_value = response
            web_search.invoke.side_effect = [
                json.dumps([evidence]),
                json.dumps({"error": "Search unavailable", "results": []}),
            ]
            model.invoke.return_value = AIMessage(content="Partial report")
            result = run_research("test", max_searches=2)
        self.assertEqual(result["status"], "completed_with_search_errors")
        self.assertEqual(result["search_count"], 2)
        self.assertEqual(result["evidence"], [evidence])


if __name__ == "__main__":
    unittest.main()
