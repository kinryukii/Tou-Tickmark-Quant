import unittest

from tickmark.evaluation import account_differences, prediction_report, rank_ic


class EvaluationTest(unittest.TestCase):
    def test_ranks_coverage_and_negative_predictions(self):
        self.assertAlmostEqual(rank_ic([(3, -1), (3, -1), (1, 1)]), -1)
        self.assertIsNone(rank_ic([(1, 0), (1, 1)]))
        meta = {str(i): dict(asset=str(i), sector="hardware", market="US", decision_at="t",
                             baseline=-i) for i in range(3)}
        def rows(pred):
            return [dict(sample_id=str(i), asset=str(i), y=y, benchmark="IT", decision_at="2024-04-01T20:05:00Z",
                         available_at="2024-04-02T13:30:00Z", end_at="2024-04-08T20:00:00Z",
                         fold=1, prediction=p, missing_reason="input" if p is None else "")
                    for i, (y, p) in enumerate(zip([0.1, -0.2, 0.2], pred))]
        group = {"A": rows([0.2, -0.18, 0]), "B": rows([0.1, 0.1, None])}
        report = prediction_report(group, meta)
        self.assertEqual(report["common_rows"], 2)
        self.assertEqual(report["methods"]["B"]["full"]["direction"]["bearish"]["missed"], 1)
        self.assertEqual(report["examples"]["B_improved"]["sample_id"], "0")
        self.assertEqual(report["examples"]["B_worsened"]["sample_id"], "1")

    def test_attribution_reconciles(self):
        groups = {k: {"metrics": dict(nav_gross=g, nav_after_cost=c, nav_after_tax=t)}
                  for k, (g, c, t) in {"A": (100, 98, 96), "B": (112, 105, 102)}.items()}
        change = account_differences(groups)["B"]
        self.assertEqual(change["after_tax_delta"], 6)
        self.assertEqual(change["execution_cost_effect"], -5)
        self.assertEqual(change["tax_effect"], -1)
