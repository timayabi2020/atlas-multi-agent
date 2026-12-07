import unittest
from unittest.mock import patch

from main import app
from research_agent import ResearchResult


class WorkflowRoutingTests(unittest.TestCase):
    def test_completed_research_runs_analysis(self):
        for status in ("completed", "completed_with_search_errors"):
            with self.subTest(status=status):
                research: ResearchResult = {
                    "summary": "Research summary",
                    "search_count": 1,
                    "sources": [],
                    "evidence": [],
                    "status": status,
                }
                with patch("main.run_research", return_value=research) as run_research:
                    result = app.invoke({"query": "Test question"})
                run_research.assert_called_once_with("Test question")
                self.assertEqual(result["research"], research)
                self.assertIsInstance(result["analysis"], str)
                self.assertNotIn("next_agent", result)

    def test_unsuccessful_research_ends_without_analysis(self):
        for status in ("failed", "insufficient_evidence"):
            with self.subTest(status=status):
                research: ResearchResult = {
                    "summary": "No report",
                    "search_count": 1,
                    "sources": [],
                    "evidence": [],
                    "status": status,
                }
                with patch("main.run_research", return_value=research) as run_research:
                    result = app.invoke({"query": "Test question"})
                run_research.assert_called_once_with("Test question")
                self.assertEqual(result["research"], research)
                self.assertNotIn("analysis", result)

    def test_existing_results_are_not_repeated(self):
        research: ResearchResult = {
            "summary": "Research summary",
            "search_count": 1,
            "sources": [],
            "evidence": [],
            "status": "completed",
        }
        with patch("main.run_research") as run_research:
            result = app.invoke({
                "query": "Test question",
                "research": research,
                "analysis": "Existing analysis",
            })
        run_research.assert_not_called()
        self.assertEqual(result["analysis"], "Existing analysis")


if __name__ == "__main__":
    unittest.main()
