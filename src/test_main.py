import unittest
from unittest.mock import patch

from main import app
from analyst_agent import AnalysisContent, AnalysisResult
from research_agent import ResearchResult


class WorkflowRoutingTests(unittest.TestCase):
    def setUp(self):
        self.content: AnalysisContent = {
            "key_insights": ["Reported fact: A reported development"],
            "business_implications": [],
            "opportunities": [],
            "risks": [],
            "evidence_gaps": ["Only search snippets are available."],
        }
        self.analysis: AnalysisResult = {**self.content, "status": "completed"}

    def test_completed_research_runs_analysis(self):
        for status in ("completed", "completed_with_search_errors"):
            with self.subTest(status=status):
                research: ResearchResult = {
                    "summary": "Research summary",
                    "search_count": 1,
                    "sources": ["https://example.com"],
                    "evidence": [{
                        "url": "https://example.com",
                        "title": "Example",
                        "snippet": "A reported development",
                    }],
                    "status": status,
                }
                with (
                    patch("main.run_research", return_value=research) as run_research,
                    patch("analyst_agent.analysis_model") as analysis_model,
                ):
                    analysis_model.invoke.return_value = self.content
                    result = app.invoke({"query": "Test question"})
                run_research.assert_called_once_with("Test question")
                analysis_model.invoke.assert_called_once()
                self.assertEqual(result["research"], research)
                self.assertEqual(result["analysis"], self.analysis)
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
                with (
                    patch("main.run_research", return_value=research) as run_research,
                    patch("main.run_analysis") as run_analysis,
                ):
                    result = app.invoke({"query": "Test question"})
                run_research.assert_called_once_with("Test question")
                run_analysis.assert_not_called()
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
        with (
            patch("main.run_research") as run_research,
            patch("main.run_analysis") as run_analysis,
        ):
            result = app.invoke({
                "query": "Test question",
                "research": research,
                "analysis": self.analysis,
            })
        run_research.assert_not_called()
        run_analysis.assert_not_called()
        self.assertEqual(result["analysis"], self.analysis)

    def test_analysis_failure_is_preserved_and_workflow_finishes(self):
        research: ResearchResult = {
            "summary": "Research summary",
            "search_count": 1,
            "sources": ["https://example.com"],
            "evidence": [{
                "url": "https://example.com",
                "title": "Example",
                "snippet": "A reported development",
            }],
            "status": "completed",
        }
        with (
            patch("main.run_research", return_value=research) as run_research,
            patch("analyst_agent.analysis_model") as analysis_model,
            patch("builtins.print") as print_message,
        ):
            analysis_model.invoke.return_value = {}
            result = app.invoke({"query": "Test question"})
        run_research.assert_called_once()
        analysis_model.invoke.assert_called_once()
        self.assertEqual(result["research"], research)
        self.assertEqual(result["analysis"]["status"], "failed")
        self.assertTrue(result["analysis"]["error"])
        print_message.assert_any_call("Analysis unsuccessful. Ending workflow")


if __name__ == "__main__":
    unittest.main()
