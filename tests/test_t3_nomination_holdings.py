import json
import unittest
from datetime import date, timedelta

from tickmark import t3_nomination_holdings as holdings


class NominationHoldingsTest(unittest.TestCase):
    def test_independent_targets_and_common_return_marks(self):
        start = date(2025, 1, 2)
        calendar = [start + timedelta(days=i) for i in range(40)]
        dates = [day.isoformat() for day in calendar if day.weekday() < 5][:26]
        panels = {
            0: {"I": [("a", 3, .01), ("b", 2, .02), ("c", 1, .03)],
                "T": [("a", 1, .01), ("b", 1, .07)], "Z": [("c", None, .50)]},
            1: {"I": [("a", -1, .50), ("b", 3, .50), ("c", 1, .50)]},
            5: {"I": [("b", 3, None), ("a", 2, .03), ("c", 1, .05)]},
            10: {"I": [("b", 1, .02), ("c", 3, .01), ("a", 2, .05)],
                 "P": [("c", 1, .02), ("d", None, .50)]},
            15: {"I": [("b", 3, -.01), ("a", 1, .04), ("c", 2, .06)]},
            25: {"I": [("c", 1, .02)]},
        }
        rows = [
            {"day": dates[i], "industry": industry, "asset": asset, "triple": score,
             "own_return": outcome, "y": -10}
            for i, industries in panels.items()
            for industry, group in industries.items()
            for asset, score, outcome in group
        ]
        report = holdings.compare(iter(rows), dates)
        json.dumps(report, allow_nan=False)
        top, hold = (report["methods"][name] for name in holdings.METHODS)
        self.assertEqual((top["entries"], top["exits"], top["switches"]), (4, 3, 3))
        self.assertEqual((hold["entries"], hold["exits"], hold["switches"]), (4, 3, 1))
        self.assertEqual((top["all_review_friction_sides"], hold["all_review_friction_sides"]), (13, 9))
        self.assertEqual((top["paired_mark_friction_sides"], hold["paired_mark_friction_sides"]), (8, 6))
        self.assertEqual(report["coverage"]["scheduled_reviews"], 6)
        self.assertEqual(report["coverage"]["industry_reviews_by_ranked_candidates"],
                         {"zero": 1, "one": 2, "two": 1, "three_or_more": 4})
        self.assertEqual(report["coverage"]["different_targets"], 2)
        self.assertEqual(report["coverage"]["paired_different_targets"], 1)
        self.assertEqual(report["coverage"]["missing_paired_outcomes"], 1)
        self.assertEqual(report["coverage"]["paired_marks"], 6)
        self.assertEqual(report["coverage"]["review_dates_with_paired_marks"], 4)
        self.assertAlmostEqual(top["gross_own_return_bps"], 100)
        self.assertAlmostEqual(hold["gross_own_return_bps"], 1000 / 6)
        delta = report["hold_two_minus_top"]
        self.assertAlmostEqual(delta["gross_own_return_bps"], 400 / 6)
        self.assertAlmostEqual(delta["own_return_after_fixed_friction_bps"]["normal"], 412 / 6)
        self.assertAlmostEqual(delta["own_return_after_fixed_friction_bps"]["high"], 444 / 6)

        without_outcomes = holdings.compare((dict(row, own_return=None) for row in rows), dates)
        self.assertIsNone(without_outcomes["hold_two_minus_top"]["gross_own_return_bps"])
        for name in holdings.METHODS:
            for metric in ("entries", "exits", "switches"):
                self.assertEqual(without_outcomes["methods"][name][metric], report["methods"][name][metric])

        with self.assertRaisesRegex(ValueError, "chronological"):
            holdings.compare(reversed(rows), dates)


if __name__ == "__main__":
    unittest.main()

