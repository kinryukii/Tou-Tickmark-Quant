import unittest

from tickmark.t4_evaluation import score


def order(key, session, y, **updates):
    return {"sample_id": key, "session": session, "side": "buy", "features": [1.0], "y": y,
            "now_fill_fraction": 0.5, "wait_fill_fraction": 1.0, "wait_move_bps": 2.0,
            "now_deviation_bps": 1.0, "wait_deviation_bps": 3.0,
            "now_unfilled_opportunity_bps": 4.0, "wait_unfilled_opportunity_bps": 0.0, **updates}


class T4EvaluationTests(unittest.TestCase):
    def test_net_savings_use_common_pairs_and_equal_session_weights(self):
        rows = [order("a", "2025-01-02", 8), order("b", "2025-01-02", -4),
                order("c", "2025-01-03", -5, wait_fill_fraction=0.0, wait_deviation_bps=None)]
        report = score("buy", iter(rows), {"a": 12, "b": 0, "c": -2})
        self.assertEqual(report["mae_bps"], {"mean": 3.5, "orders": 3, "sessions": 2})
        self.assertEqual(report["paired_net_savings_bps"]["always_immediate"]["mean"], 2.5)
        self.assertEqual(report["paired_net_savings_bps"]["fixed_time"]["mean"], 1.0)
        self.assertEqual(report["counts"]["paired_tie_immediate"], 1)
        model = report["execution"]["model"]
        self.assertEqual(model["fill_fraction"]["mean"], 0.25)
        self.assertEqual(model["deviation_bps"], {"mean": 1.0, "orders": 2, "sessions": 1})
        self.assertEqual(model["unfilled_order_fraction"]["mean"], 0.5)
        self.assertEqual(model["partially_filled_order_fraction"]["mean"], 0.5)

    def test_forecasts_stream_one_session_at_a_time(self):
        rows = [order("b", "2025-01-02", 5), order("a", "2025-01-02", 3),
                order("c", "2025-01-03", -2)]
        estimates = [(r["session"], r["sample_id"], 2) for r in reversed(rows[:2])] + [
                    ("2025-01-03", "c", 2)]
        self.assertEqual(score("buy", rows, iter(estimates)), score("buy", rows, {"a":2, "b":2, "c":2}))
        for invalid in [estimates[1:] + [("2025-01-04", "x", 2)], estimates + estimates[-1:]]:
            with self.assertRaises(ValueError):
                score("buy", rows, iter(invalid))

    def test_coverage_and_unscored_values(self):
        rows = [order("a", "2025-01-02", None), order("b", "2025-01-02", 4, features=None),
                order("c", "2025-01-03", 1)]
        report = score("sell", (r | {"side": "sell"} for r in rows), {"a": 0.5})
        self.assertEqual(report["counts"]["missing_future_label"], 1)
        self.assertEqual(report["counts"]["missing_current_features"], 1)
        self.assertEqual(report["counts"]["missing_prediction"], 2)
        self.assertEqual(report["counts"]["missing_prediction_with_features"], 1)
        self.assertEqual(report["counts"]["predictions"], 1)
        self.assertEqual(report["counts"]["paired"], 0)
        self.assertIsNone(report["mae_bps"]["mean"])
        self.assertIsNone(report["execution"]["fixed_time"]["fill_fraction"]["mean"])

    def test_reject_misattribution_and_invalid_values(self):
        valid = order("a", "2025-01-02", 1)
        for rows, predictions in [
                ([valid], {"b": 2}), ([valid, valid], {"a": 2}),
                ([valid | {"features": None}], {"a": 2}), ([valid], {"a": float("nan")}),
                ([valid | {"side": "sell"}], {}), ([valid | {"session": "2026-01-02"}], {}),
                ([valid | {"now_fill_fraction": 1.1}], {"a": 2})]:
            with self.subTest(rows=rows, predictions=predictions), self.assertRaises(ValueError):
                score("buy", iter(rows), predictions)
