import unittest

import numpy as np

from tickmark import t2_dcc, t2_etf, t2_etf_models


class DccTests(unittest.TestCase):
    @staticmethod
    def _small_fixture():
        data = t2_etf._fixture()
        return {key: data[key][:210] if key != "symbols" else data[key]
                for key in ("sessions", "symbols", "decision_at", "returns")}

    @staticmethod
    def _signals(data):
        returns = data["returns"]
        symbols = data["symbols"]
        complete = t2_etf_models._roll_missing(returns, 60)
        for i, day in enumerate(data["sessions"]):
            relation, _ = t2_etf_models._relationship(returns, i, symbols, 0, 60, 20, 2, complete)
            yield {"session": day, "decision_at": data["decision_at"][i], "relationship": relation}

    def test_common_support_and_matrix_normalization(self):
        data = self._small_fixture()
        forecast, realized = [], []
        report = t2_dcc.evaluate(data, self._signals(data), cutoff="2026-01-01",
                                 forecast_sink=forecast.append, evaluation_sink=realized.append)
        count = report["common_support"]["dates"]
        self.assertGreater(count, 50)
        self.assertEqual(count, len(realized))
        self.assertEqual(set(report["common_support"]["mean_pairwise_corr_mse"]), set(t2_dcc.METHODS))
        self.assertEqual(count, sum(x["dates"] for x in report["nonoverlapping_offset_checks"].values()))
        self.assertEqual(report["common_support"]["pair_observations"], sum(x["pairs"] for x in realized))
        self.assertGreater(report["coverage"]["baseline_score_dates_lost_on_common_support"], 0)
        self.assertGreater(len(forecast), len(realized))
        self.assertNotIn("realized_through", next(iter(forecast)))
        self.assertEqual(data["sessions"].index(realized[0]["realized_through"]) -
                         data["sessions"].index(realized[0]["session"]), t2_dcc.HORIZON)
        for name, tri in forecast[-1]["packed_correlation"].items():
            self.assertIn(name, t2_dcc.METHODS)
            corr = t2_dcc._unpack(tri, len(forecast[-1]["symbols"]))
            np.testing.assert_allclose(np.diag(corr), 1)
            self.assertGreater(np.linalg.eigvalsh(corr).min(), -1e-10)

    def test_current_and_future_changes_leave_asof_history_fixed(self):
        data = self._small_fixture()
        altered = {**data, "returns": data["returns"].copy()}
        altered["returns"][140:] *= 0.5
        output = []
        for prepared in (data, altered):
            forecasts = []
            t2_dcc.evaluate(prepared, self._signals(prepared), cutoff="2026-01-01", forecast_sink=forecasts.append)
            output.append([r for r in forecasts if r["session"] <= data["sessions"][140]])
        self.assertEqual(output[0], output[1])

    def test_rejects_incompatible_clock_and_future_samples(self):
        data = self._small_fixture()
        with self.assertRaisesRegex(ValueError, "strictly within development"):
            t2_dcc.evaluate(data, self._signals(data), cutoff=data["sessions"][-1])
        bad = iter(self._signals(data))
        first = {**next(bad), "session": "2011-12-30"}
        with self.assertRaisesRegex(ValueError, "calendars"):
            t2_dcc.evaluate(data, [first, *bad], cutoff="2026-01-01")


    def test_technology_three_way_comparison_on_available_and_all_45_pairs(self):
        fixture = t2_etf._fixture(tech_subsectors=True)
        data = {**fixture, "returns": fixture["returns"][:1150], "sessions": fixture["sessions"][:1150],
                "decision_at": fixture["decision_at"][:1150]}
        realized = []
        report = t2_dcc.evaluate(data, self._signals(data), cutoff="2026-01-01", tech_comparison=True,
                                 evaluation_sink=realized.append)
        self.assertEqual(report["reference"], "XLK")
        full = report["full_basket"]
        self.assertEqual(full["symbols"], list(data["symbols"][1:]))
        self.assertEqual(full["pairs_per_date"], 45)
        self.assertGreater(report["common_support"]["dates"], full["common_support"]["dates"])
        self.assertGreater(full["common_support"]["dates"], 100)
        self.assertEqual(full["common_support"]["pair_observations"], 45 * full["common_support"]["dates"])
        self.assertEqual(set(full["common_support"]["mean_pairwise_corr_mse"]), set(t2_dcc.TECH_METHODS))
        self.assertEqual(set(full["baseline_full_support"]["mean_pairwise_corr_mse"]), {"sample", "ledoit_wolf"})
        self.assertGreater(report["coverage"]["full_basket_baseline_score_dates_lost_on_common_support"], 0)
        full_scored_dates = [row["session"] for row in realized if row["pairs"] == 45]
        self.assertEqual(len(full_scored_dates), full["common_support"]["dates"])
        self.assertEqual(full["common_support"]["session_range"], [full_scored_dates[0], full_scored_dates[-1]])
        for scope in (report, full):
            offsets = scope["nonoverlapping_offset_checks"]
            self.assertEqual(len(offsets), 20)
            self.assertEqual(sum(row["dates"] for row in offsets.values()), scope["common_support"]["dates"])

    def test_technology_comparison_rejects_wrong_reference_and_basket(self):
        fixture = t2_etf._fixture(tech_subsectors=True)
        for data in ({**fixture, "reference": "SPY"}, {**fixture, "symbols": fixture["symbols"][:-1]}):
            with self.assertRaisesRegex(ValueError, "XLK reference and ten"):
                t2_dcc.evaluate(data, (), cutoff="2026-01-01", tech_comparison=True)
