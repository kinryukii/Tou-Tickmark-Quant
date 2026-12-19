import unittest
from datetime import date, timedelta

import numpy as np

from tickmark.t2_etf_models import evaluate


class T2ETFModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(47)
        self.symbols = ("SPY", "S1", "S2", "S3")
        self.days = [(date(2019, 1, 1)+timedelta(days=i)).isoformat() for i in range(220)]
        self.returns = rng.normal(0, .01, size=(220, 4))
        self.returns[:, 1:] += .5 * self.returns[:, [0]]
        self.returns[:111, 3] = np.nan
        self.open = np.full((220, 4), 100.0)
        self.close = self.open * (1 + np.nan_to_num(self.returns))

    def _run(self, returns=None, **extra):
        return evaluate(self.days, self.symbols, self.returns if returns is None else returns,
                        adjusted_open=self.open, adjusted_close=self.close, rolling=20,
                        future_window=7, min_train_dates=40, fold_dates=25, **extra)

    def _assert_close(self, expected, actual):
        if isinstance(expected, dict):
            self.assertEqual(list(expected), list(actual))
            for key in expected:
                self._assert_close(expected[key], actual[key])
        elif isinstance(expected, list):
            self.assertEqual(len(expected), len(actual))
            for a, b in zip(expected, actual):
                self._assert_close(a, b)
        elif isinstance(expected, float):
            self.assertAlmostEqual(expected, actual, delta=1e-11)
        else:
            self.assertEqual(expected, actual)

    def test_methods_and_panel_equivalent_across_engine_paths(self):
        reference, reference_days, final = self._run(stage=0)
        self.assertGreater(reference["coverage"]["paired_lead_rows"], 100)
        self.assertEqual(set(final["baselines"]), {"S1", "S2", "S3"})
        self.assertEqual(reference_days[50]["relationship"]["symbols"], ["S1", "S2"])
        self.assertEqual(reference_days[-1]["relationship"]["symbols"], ["S1", "S2", "S3"])
        for stage in (1,2):
            path = []
            report, records, actual_final = self._run(stage=stage, record_sink=path.append)
            self.assertEqual(records, [])
            self._assert_close(reference, report)
            self._assert_close(reference_days, path)
            self.assertEqual(set(actual_final["baselines"]), set(final["baselines"]))

    def test_asof_outputs_invariant_to_current_and_future_changes(self):
        first, rows, _ = self._run(stage=2, fit_final=False)
        changed = self.returns.copy()
        changed[150:, 1:] = .025
        _, later, _ = self._run(returns=changed, stage=2, fit_final=False)
        self.assertGreater(first["coverage"]["scored_relationship_dates"], 0)
        for i in range(151):
            self._assert_close(rows[i]["relationship"], later[i]["relationship"])
            self._assert_close(rows[i]["lead_forecast"], later[i]["lead_forecast"])
        self.assertNotEqual(rows[149]["outcomes"]["relationship"], later[149]["outcomes"]["relationship"])

    def test_technology_reference_changes_universe_without_changing_fit(self):
        broad, _, _ = self._run(stage=2)
        symbols = ("XLK", *self.symbols[1:])
        tech, rows, final = evaluate(
            self.days, symbols, self.returns, adjusted_open=self.open,
            adjusted_close=self.close, rolling=20, future_window=7,
            min_train_dates=40, fold_dates=25, reference="XLK",
        )
        self.assertEqual(final["market"], "XLK")
        self.assertEqual(set(final["baselines"]), set(symbols[1:]))
        self.assertEqual(tech["leading"]["fold_trace"], broad["leading"]["fold_trace"])
        self.assertEqual(tech["leading"]["target"], broad["leading"]["target"])
        self.assertEqual(tech["coverage"], broad["coverage"])
        for key, expected in broad["leading"]["metrics"].items():
            self.assertAlmostEqual(tech["leading"]["metrics"][key.replace("spy", "xlk")], expected)
        self.assertEqual(set(rows[-1]["lead_forecast"]["S1"]), {"own_xlk", "own_xlk_peer"})

    def test_exclusive_cutoff_is_enforced_before_fit(self):
        with self.assertRaisesRegex(ValueError, "strictly within development"):
            self._run(cutoff=self.days[-1])

