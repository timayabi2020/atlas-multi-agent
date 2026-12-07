import unittest
from unittest.mock import patch

from main import app
from analyst_agent import AnalysisContent, AnalysisResult
from research_agent import ResearchResult
from strategy_agent import StrategyContent, StrategyResult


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
        self.strategy_content: StrategyContent = {
            "executive_summary": "Validate evidence before committing resources.",
            "recommendations": [{
                "title": "Validate the reported development",
                "description": "Review primary evidence before making commitments.",
                "rationale": "Only search snippets are currently available.",
                "priority": "high",
                "time_horizon": "short_term",
                "success_metrics": ["Track verified claims."],
                "risks": ["The reported development may be unsupported."],
                "supporting_sources": ["https://example.com"],
            }],
            "implementation_considerations": ["Assign evidence review responsibilities."],
            "assumptions": ["Primary evidence can be obtained."],
            "limitations": ["Only search snippets are available."],
        }
        self.strategy: StrategyResult = {**self.strategy_content, "status": "completed"}

    def test_completed_research_runs_analysis_and_strategy(self):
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
                    patch("strategy_agent.strategy_model") as strategy_model,
                ):
                    analysis_model.invoke.return_value = self.content
                    strategy_model.invoke.return_value = self.strategy_content
                    result = app.invoke({"query": "Test question"})
                run_research.assert_called_once_with("Test question")
                analysis_model.invoke.assert_called_once()
                strategy_model.invoke.assert_called_once()
                self.assertEqual(result["research"], research)
                self.assertEqual(result["analysis"], self.analysis)
                self.assertEqual(result["strategy"], self.strategy)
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
                    patch("main.run_strategy") as run_strategy,
                ):
                    result = app.invoke({"query": "Test question"})
                run_research.assert_called_once_with("Test question")
                run_analysis.assert_not_called()
                run_strategy.assert_not_called()
                self.assertEqual(result["research"], research)
                self.assertNotIn("analysis", result)
                self.assertNotIn("strategy", result)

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
            patch("main.run_strategy") as run_strategy,
        ):
            result = app.invoke({
                "query": "Test question",
                "research": research,
                "analysis": self.analysis,
                "strategy": self.strategy,
            })
        run_research.assert_not_called()
        run_analysis.assert_not_called()
        run_strategy.assert_not_called()
        self.assertEqual(result["analysis"], self.analysis)
        self.assertEqual(result["strategy"], self.strategy)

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
            patch("main.run_strategy") as run_strategy,
            patch("builtins.print") as print_message,
        ):
            analysis_model.invoke.return_value = {}
            result = app.invoke({"query": "Test question"})
        run_research.assert_called_once()
        analysis_model.invoke.assert_called_once()
        run_strategy.assert_not_called()
        self.assertEqual(result["research"], research)
        self.assertEqual(result["analysis"]["status"], "failed")
        self.assertTrue(result["analysis"]["error"])
        self.assertNotIn("strategy", result)
        print_message.assert_any_call("Analysis unsuccessful. Ending workflow")

    def test_existing_analysis_proceeds_directly_to_strategy(self):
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
            patch("main.run_strategy", return_value=self.strategy) as run_strategy,
        ):
            result = app.invoke({
                "query": "Test question",
                "research": research,
                "analysis": self.analysis,
            })
        run_research.assert_not_called()
        run_analysis.assert_not_called()
        run_strategy.assert_called_once_with("Test question", research, self.analysis)
        self.assertEqual(result["strategy"], self.strategy)

    def test_strategy_failure_is_preserved_and_workflow_finishes(self):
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
            patch("strategy_agent.strategy_model") as strategy_model,
            patch("builtins.print") as print_message,
        ):
            strategy_model.invoke.return_value = {}
            result = app.invoke({
                "query": "Test question",
                "research": research,
                "analysis": self.analysis,
            })
        strategy_model.invoke.assert_called_once()
        self.assertEqual(result["research"], research)
        self.assertEqual(result["analysis"], self.analysis)
        self.assertEqual(result["strategy"]["status"], "failed")
        self.assertTrue(result["strategy"]["error"])
        print_message.assert_any_call("Strategy unsuccessful. Ending workflow")


if __name__ == "__main__":
    unittest.main()
