import unittest

from tickmark import t3_direction_evaluation as score


def row(day, asset, sector, own, relative, *, a=None, b=None, direction=None, prior=None):
    return {
        "decision_at": day + "T21:05:00+00:00", "asset": asset, "industry": sector,
        "own_return": own, "y": relative, "historical_probabilities": prior,
        "direction_predictions": direction or {},
        "rank_predictions": {"relative_20": a, "challenger": b},
    }


class DirectionEvaluationTests(unittest.TestCase):
    def score(self, rows):
        return score.evaluate(rows, direction_methods=("logistic", "double_ridge", "direct_ridge"),
                              rank_methods=("relative_20", "challenger"),
                              rank_fusion={"blend": ("relative_20", "challenger")})

    def test_calibration_paired_support_and_direction_on_unclassified(self):
        day = "2024-01-04"
        sample = [
            row(day, "A", None, -.02, None, prior=(.4, .2, .4),
                direction={"logistic": {"probabilities": (.7, .1, .2)},
                           "double_ridge": {"gain": .003, "loss": .013, "return": -.010},
                           "direct_ridge": {"return": .005}}),
            row(day, "B", "XLK", -.001, .01, direction={"logistic": {"probabilities": (.2, .6, .2)}}),
            row(day, "C", "XLK", -.025, -.01, direction={"logistic": {"probabilities": (.1, .2, .7)}}),
            row(day, "D", "XLK", -.04, -.02),
        ]
        result = self.score(sample)
        outcomes = result["aggregate"]["own_direction"]
        logistic = outcomes["logistic"]
        self.assertEqual(logistic["labelled_rows"], 4)
        self.assertEqual(logistic["confusion"]["flat"]["flat"], 1)
        self.assertEqual(logistic["realized_drops"]["missed_with_a_call"], 1)
        self.assertEqual(logistic["realized_drops"]["prediction_unavailable"], 1)
        evidence = logistic["calibration"]
        self.assertEqual(evidence["rows"], 3)
        self.assertEqual(evidence["historical_pair"]["rows"], 1)
        self.assertAlmostEqual(evidence["historical_pair"]["model_brier"], .14)
        self.assertAlmostEqual(evidence["historical_pair"]["historical_brier"], .56)
        self.assertEqual(sum(r["rows"] for r in evidence["reliability"]["down"]), 3)
        self.assertEqual(result["by_industry"]["unclassified"]["coverage"]["own_labelled_rows"], 1)
        self.assertAlmostEqual(outcomes["double_ridge"]["positive_contributions"]["loss"]["mae_bps"], 70)
        self.assertEqual(outcomes["double_ridge"]["calibration"]["rows"], 0)
        self.assertEqual(outcomes["direct_ridge"]["confusion"]["down"]["up"], 1)
        self.assertEqual(result["actual_account"]["status"], "unavailable")

    def test_gross_components_reconcile_and_singletons_are_counted(self):
        day = "2024-01-04"
        sample = [
            row(day, "A", "XLK", -.03, -.01, a=2, b=0),
            row(day, "B", "XLK", .02, .04, a=0, b=2),
            row(day, "C", "XLF", -.01, .03, a=4, b=4),
        ]
        result = self.score(sample)["aggregate"]
        rank = result["within_industry_rank"]["common"]
        self.assertEqual(rank["challenger"]["coverage"]["singleton_candidate_dates"], 1)
        self.assertAlmostEqual(rank["challenger"]["metrics"]["top_own_bps"]["date_equal_mean"], 200.)
        self.assertAlmostEqual(rank["challenger"]["metrics"]["top_relative_bps"]["date_equal_mean"], 400.)
        self.assertEqual(rank["blend"]["coverage"]["tied_top_dates"], 1)
        pair = result["gross_decision_diagnostics"]["challenger"]
        for decision in ("top_selection", "bottom_exclusion"):
            d = pair[decision]
            self.assertEqual(d["eligible_pairs"], 1)
            self.assertAlmostEqual(d["mean_delta_bps"], 500.)
            self.assertAlmostEqual(d["gross_contributions"]["more_earned"]["sum_bps"], 200.)
            self.assertAlmostEqual(d["gross_contributions"]["loss_avoided"]["sum_bps"], 300.)

    def test_missing_head_outcome_is_not_backfilled(self):
        day = "2024-01-04"
        sample = [
            row(day, "A", "XLK", .01, .04, a=3, b=2),
            row(day, "B", "XLK", None, None, a=1, b=4),
            row(day, "C", "XLK", -.02, -.01, a=0, b=0),
        ]
        result = self.score(sample)["aggregate"]
        by_method = result["within_industry_rank"]
        self.assertEqual(by_method["common"]["relative_20"]["metrics"]["top_own_bps"]["dates"], 0)
        self.assertEqual(by_method["available"]["relative_20"]["metrics"]["top_own_bps"]["dates"], 1)
        self.assertEqual(by_method["available"]["challenger"]["metrics"]["top_own_bps"]["dates"], 0)
        pair = result["gross_decision_diagnostics"]["challenger"]["top_selection"]
        self.assertEqual(pair["different_selections"], 1)
        self.assertEqual(pair["observed_pairs"], 0)

    def test_invalid_probability_and_outside_development_fail(self):
        with self.assertRaisesRegex(ValueError, "sum to one"):
            self.score([row("2024-01-04", "A", "XLK", .01, .02,
                            direction={"logistic": {"probabilities": (.4, .4, .4)}})])
        with self.assertRaisesRegex(ValueError, "before cutoff"):
            self.score([row("2026-01-01", "A", "XLK", .01, .02)])
