"""
Automated Regression Test Suite for Video Transcript Clipping Agent.
Tests the 3 assessment test cases and dynamic runtime handling.
"""

import json
import unittest
from agent import TranscriptClippingAgent
from utils import load_transcript, verify_evidence
from tools import search_transcript, rank_candidates, resolve_boundaries


class TestTranscriptClippingAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = TranscriptClippingAgent()
        cls.lifecycle_data = load_transcript("data/demo_engineering_lifecycle.json")
        cls.pricing_data = load_transcript("data/demo_multiple_matches.json")
        cls.onboarding_data = load_transcript("data/demo_ambiguous_speakers.json")

    def test_regression_test_1_bug_handling(self):
        """
        TEST 1:
        Request: "Find the part where they explain how bugs are handled."
        Expected:
        - Start word = 29 ("How") at ~25.0s
        - End word = 57 ("sprint.") at ~53.0s
        - Excludes preceding words 23–28 ("Friday for testing and release preparation.")
        - Excludes following words starting at 58 ("Does the team use automated testing...")
        """
        query = "Find the part where they explain how bugs are handled."
        result = self.agent.run(query, self.lifecycle_data)

        self.assertTrue(result["success"])
        b = result["boundary_result"]
        
        # Verify exact word boundaries
        self.assertEqual(b["final_start_word"], 29, f"Start word should be 29, got {b['final_start_word']}")
        self.assertEqual(b["final_end_word"], 57, f"End word should be 57, got {b['final_end_word']}")
        
        # Verify timestamps match transcript evidence
        self.assertAlmostEqual(b["start_timestamp"], 25.0, delta=0.5)
        self.assertAlmostEqual(b["end_timestamp"], 53.0, delta=0.5)

        # Verify exact word texts
        start_word_text = self.lifecycle_data["words"][29]["word"]
        end_word_text = self.lifecycle_data["words"][57]["word"]
        self.assertEqual(b["final_start_word_text"], start_word_text)
        self.assertEqual(b["final_end_word_text"], end_word_text)

        # Verify final clip includes question and answer
        clip_text = b["selected_text"]
        self.assertIn("How do you handle bugs", clip_text)
        self.assertIn("Critical bugs are fixed immediately", clip_text)
        self.assertIn("scheduled for a later sprint", clip_text)

        # Verify excluded context
        self.assertNotIn("Friday for testing", clip_text)
        self.assertNotIn("Does the team use automated testing", clip_text)

        print("\n[PASSED] TEST 1: Bug Handling Boundary Resolution (Words 29–57, 25.0s–53.0s)")

    def test_regression_test_2_release_decision(self):
        """
        TEST 2:
        Request: "Find the part where they explain how testing affects the release decision."
        Expected:
        - Identifies the release-decision explanation (words 86–118), NOT the general automated CI testing (words 58–85).
        """
        query = "Find the part where they explain how testing affects the release decision."
        result = self.agent.run(query, self.lifecycle_data)

        self.assertTrue(result["success"])
        b = result["boundary_result"]

        self.assertEqual(b["final_start_word"], 86, f"Start word should be 86, got {b['final_start_word']}")
        self.assertEqual(b["final_end_word"], 119, f"End word should be 119, got {b['final_end_word']}")

        clip_text = b["selected_text"]
        self.assertIn("How does testing affect the release decision", clip_text)
        self.assertIn("release decision is blocked immediately", clip_text)
        self.assertNotIn("unit test suites", clip_text)

        print("\n[PASSED] TEST 2: Release Decision Testing Gates (Words 86–118)")

    def test_regression_test_3_ambiguous_testing(self):
        """
        TEST 3:
        Request: "Find the part where they discuss testing."
        Expected:
        - Returns multiple candidate sections.
        - Ranks candidates with distinct scores and reasons.
        - Produces an auditable explanation distinguishing candidate options.
        """
        query = "Find the part where they discuss testing."
        result = self.agent.run(query, self.lifecycle_data)

        self.assertTrue(result["success"])
        candidates = result["candidates"]
        self.assertGreaterEqual(len(candidates), 2, "Ambiguous query should yield multiple candidate sections.")

        # Verify ranking is sorted
        for i in range(len(candidates) - 1):
            self.assertGreaterEqual(candidates[i]["score"], candidates[i + 1]["score"])

        explanation = result["auditable_explanation"]
        self.assertIn("candidates_considered", explanation)
        self.assertIn("ambiguity_analysis", explanation)

        print(f"\n[PASSED] TEST 3: Ambiguous Testing Query (Returned {len(candidates)} candidates with rankings)")

    def test_demo_1_pricing_model(self):
        """Verify Demo 1 Pricing Model multi-match evaluation."""
        query = "Find the part where they explain the pricing model."
        result = self.agent.run(query, self.pricing_data)
        self.assertTrue(result["success"])
        b = result["boundary_result"]
        self.assertEqual(b["final_start_word"], 47)
        self.assertEqual(b["final_end_word"], 111)
        print("\n[PASSED] Demo 1: Pricing Model Resolution (Words 47–111)")

    def test_dynamic_custom_transcript_upload(self):
        """Verify that arbitrary dynamic transcripts with different word IDs/lengths work cleanly."""
        custom_data = {
            "title": "Custom Upload Test",
            "words": [
                {"index": 0, "word": "Introduction", "start": 0.0, "end": 0.5},
                {"index": 1, "word": "to", "start": 0.6, "end": 0.8},
                {"index": 2, "word": "database", "start": 0.9, "end": 1.4},
                {"index": 3, "word": "migrations.", "start": 1.5, "end": 2.2},
                {"index": 4, "word": "How", "start": 3.0, "end": 3.3},
                {"index": 5, "word": "do", "start": 3.35, "end": 3.55},
                {"index": 6, "word": "we", "start": 3.6, "end": 3.8},
                {"index": 7, "word": "execute", "start": 3.85, "end": 4.3},
                {"index": 8, "word": "zero", "start": 4.35, "end": 4.65},
                {"index": 9, "word": "downtime", "start": 4.7, "end": 5.2},
                {"index": 10, "word": "database", "start": 5.25, "end": 5.8},
                {"index": 11, "word": "migrations?", "start": 5.85, "end": 6.5},
                {"index": 12, "word": "We", "start": 6.8, "end": 7.0},
                {"index": 13, "word": "apply", "start": 7.05, "end": 7.4},
                {"index": 14, "word": "expand", "start": 7.45, "end": 7.9},
                {"index": 15, "word": "and", "start": 7.95, "end": 8.15},
                {"index": 16, "word": "contract", "start": 8.2, "end": 8.7},
                {"index": 17, "word": "schema", "start": 8.75, "end": 9.2},
                {"index": 18, "word": "phases.", "start": 9.25, "end": 9.8},
                {"index": 19, "word": "Next", "start": 10.5, "end": 10.8},
                {"index": 20, "word": "let", "start": 10.85, "end": 11.05},
                {"index": 21, "word": "us", "start": 11.1, "end": 11.3},
                {"index": 22, "word": "discuss", "start": 11.35, "end": 11.75},
                {"index": 23, "word": "redis", "start": 11.8, "end": 12.2},
                {"index": 24, "word": "caching.", "start": 12.25, "end": 12.8}
            ]
        }
        query = "Find the part where they explain zero downtime database migrations."
        result = self.agent.run(query, custom_data)
        self.assertTrue(result["success"])
        b = result["boundary_result"]
        self.assertEqual(b["final_start_word"], 4, "Should dynamically start at word 4 ('How')")
        self.assertEqual(b["final_end_word"], 18, "Should dynamically end at word 18 ('phases.')")
        print("\n[PASSED] Dynamic Custom Transcript Upload Test (Words 4–18)")

    def test_word_id_and_timestamp_consistency(self):
        """
        Verify that word_id, word_text, and timestamps are pulled directly and accurately
        from the transcript objects without assuming array index == word_id.
        """
        custom_data_with_custom_ids = {
            "title": "Custom Word IDs Test",
            "words": [
                {"id": 101, "word": "Welcome", "start": 1.2, "end": 1.6},
                {"id": 102, "word": "everyone.", "start": 1.7, "end": 2.1},
                {"id": 103, "word": "How", "start": 3.0, "end": 3.3},
                {"id": 104, "word": "do", "start": 3.35, "end": 3.55},
                {"id": 105, "word": "we", "start": 3.6, "end": 3.8},
                {"id": 106, "word": "handle", "start": 3.85, "end": 4.2},
                {"id": 107, "word": "security", "start": 4.25, "end": 4.8},
                {"id": 108, "word": "vulnerabilities?", "start": 4.85, "end": 5.6},
                {"id": 109, "word": "Security", "start": 6.0, "end": 6.4},
                {"id": 110, "word": "patches", "start": 6.45, "end": 6.9},
                {"id": 111, "word": "are", "start": 6.95, "end": 7.15},
                {"id": 112, "word": "deployed", "start": 7.2, "end": 7.7},
                {"id": 113, "word": "within", "start": 7.75, "end": 8.05},
                {"id": 114, "word": "twenty-four", "start": 8.1, "end": 8.6},
                {"id": 115, "word": "hours.", "start": 8.65, "end": 9.1},
                {"id": 116, "word": "Next", "start": 10.0, "end": 10.3},
                {"id": 117, "word": "let", "start": 10.35, "end": 10.55},
                {"id": 118, "word": "us", "start": 10.6, "end": 10.8},
                {"id": 119, "word": "discuss", "start": 10.85, "end": 11.2},
                {"id": 120, "word": "budgets.", "start": 11.25, "end": 11.7}
            ]
        }
        query = "Find the part where they explain how security vulnerabilities are handled."
        result = self.agent.run(query, custom_data_with_custom_ids)
        self.assertTrue(result["success"])
        b = result["boundary_result"]
        
        # Word IDs must match custom ID values (103 and 115), not array indices (2 and 14)
        self.assertEqual(b["final_start_word"], 103, "Start word ID must match transcript ID (103)")
        self.assertEqual(b["final_end_word"], 115, "End word ID must match transcript ID (115)")
        self.assertEqual(b["final_start_word_text"], "How")
        self.assertEqual(b["final_end_word_text"], "hours.")
        self.assertEqual(b["start_timestamp"], 3.0)
        self.assertEqual(b["end_timestamp"], 9.1)
        
        # Verify explanation consistency
        exp = result["auditable_explanation"]
        self.assertEqual(exp["start_boundary"]["word_index"], 103)
        self.assertEqual(exp["start_boundary"]["word_text"], "How")
        self.assertEqual(exp["start_boundary"]["timestamp"], 3.0)
        self.assertEqual(exp["end_boundary"]["word_index"], 115)
        self.assertEqual(exp["end_boundary"]["word_text"], "hours.")
        self.assertEqual(exp["end_boundary"]["timestamp"], 9.1)
        
        print("\n[PASSED] Word ID & Timestamp Mapping Consistency Test (IDs 103–115, 3.0s–9.1s)")


if __name__ == "__main__":
    unittest.main()
