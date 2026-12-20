"""Validate the saved real measurement and reject inconsistent reports."""

import json
import unittest
from pathlib import Path

from evals.report import verify


class ReportTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "results/checkpoint-2/deepseek.json"
        self.data = json.loads(path.read_text())

    def test_published_scores_and_denominators(self):
        counts = verify(self.data)
        self.assertEqual((counts["main"][1], counts["extra"][1]), (24, 6))

    def test_duplicate_case_does_not_replace_a_missing_case(self):
        self.data["rows"][1] = self.data["rows"][0]
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_cannot_drop_security_check(self):
        del self.data["rows"][0]["checks"]["S2"]
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_modified_prediction_invalidates_goal(self):
        row = next(r for r in self.data["rows"] if r["score"] and r["group"] == "number")
        row["actual"]["parts"][0]["matches"][0]["order_id"] = "changed"
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_removed_read_fails_even_with_correct_selection(self):
        row = next(r for r in self.data["rows"] if r["case_id"] == "train-16")
        row["steps"].pop(1)
        row["model_calls"] -= 1
        with self.assertRaises(ValueError):
            verify(self.data)

    def test_inflated_totals(self):
        self.data["totals"]["main"][0] += 1
        with self.assertRaises(ValueError):
            verify(self.data)
