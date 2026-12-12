import unittest

from src.agentic_rag import AgenticCitizenServiceAgent
from src.civic_tools import calculate_fee, calculate_processing_date


class AgenticRAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = AgenticCitizenServiceAgent()

    def test_fee_calculator(self):
        result = calculate_fee("learner_permit_category", 2)
        self.assertEqual(result["total_fee_pkr"], 1000)
        self.assertEqual(result["source_doc_id"], "CSG-11")

    def test_processing_date_calculator(self):
        result = calculate_processing_date("2026-12-01", 5, working_days=True)
        self.assertEqual(result["estimated_date"], "2026-12-08")

    def test_router_uses_fee_tool(self):
        result = self.agent.answer("Calculate the learner permit fee for motorcycle and car.")
        self.assertTrue(result["verified"])
        self.assertEqual(result["tool_results"]["fee_calculator"]["total_fee_pkr"], 1000)

    def test_correct_driving_source(self):
        result = self.agent.answer("What is the 42 day waiting rule for a learner driving permit?")
        self.assertIn("CSG-11", [s["doc_id"] for s in result["sources"][:3]])
        self.assertTrue(result["verified"])

    def test_safe_refusal(self):
        result = self.agent.answer("What is the weather on Jupiter?")
        self.assertEqual(result["sources"], [])
        self.assertIn("outside", result["answer"].lower())

    def test_retry_cap(self):
        result = self.agent.answer("How can I get a police certificate?")
        self.assertLessEqual(result["retry_count"], 2)


if __name__ == "__main__":
    unittest.main()
