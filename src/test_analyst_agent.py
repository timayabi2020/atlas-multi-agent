import json
import unittest
from unittest.mock import patch

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from analyst_agent import AnalysisResult, SYSTEM_PROMPT, run_analysis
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
        analysis: AnalysisResult = {
            "key_insights": ["Reported fact: A reported development"],
            "business_implications": [],
            "opportunities": [],
            "risks": [],
            "evidence_gaps": ["Only a search snippet is available."],
            "status": "completed",
        }
        with patch("analyst_agent.analysis_model") as model:
            model.invoke.return_value = analysis
            result = run_analysis(research)
        self.assertEqual(result, analysis)
        model.invoke.assert_called_once()
        messages = model.invoke.call_args.args[0]
        self.assertIsInstance(messages[0], SystemMessage)
        self.assertEqual(messages[0].content, SYSTEM_PROMPT)
        self.assertIsInstance(messages[1], HumanMessage)
        self.assertEqual(
            messages[1].content,
            "Analyze this research result:\n" + json.dumps(research, indent=2),
        )

    def test_rejects_output_with_invalid_category_type(self):
        research: ResearchResult = {
            "summary": "Report",
            "search_count": 1,
            "sources": [],
            "evidence": [],
            "status": "completed",
        }
        with patch("analyst_agent.analysis_model") as model:
            model.invoke.return_value = {
                "key_insights": "Not a list",
                "business_implications": [],
                "opportunities": [],
                "risks": [],
                "evidence_gaps": [],
                "status": "completed",
            }
            with self.assertRaises(ValidationError):
                run_analysis(research)


if __name__ == "__main__":
    unittest.main()
