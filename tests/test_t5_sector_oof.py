"""Synthetic regressions for the T5 sector supply; no project data is read."""
import unittest
from datetime import datetime, timezone
from math import nan

from tickmark import t1_fit, t5_sector_oof as supplier


class SectorOOFTests(unittest.TestCase):
    def setUp(self):
        self.days = ["2025-01-0" + day for day in ("2", "3", "6", "7", "8", "9")]
        self.calendar = {d: tuple(d + "T" + t + ":00+00:00" for t in ("14:30", "21:00", "21:05"))
                         for d in self.days}
        self.start, self.end = self.calendar[self.days[1]][0], self.calendar[self.days[5]][1]
        self.decision = self.calendar[self.days[0]][2]
        self.market = dict(asset="SPY", unit="return", method=t1_fit.PRIMARY, prediction=0.01,
                           decision_at=self.decision, available_at=self.start,
                           features_available_at=self.decision, end_at=self.end)
        self.industry = dict(session=self.days[0], decision_at=self.decision,
                             lead_forecast={"XLK": {"own_spy": 0.024, "own_spy_peer": -1}})
        self.sectors = ["XLK", "XLC"]

    def panel(self):
        rows = supplier._pair(self.calendar, [self.market], [self.industry], self.sectors)
        return supplier.Panel({"sectors": self.sectors}, rows)

    def test_origin_open_and_expiry(self):
        panel = self.panel()
        at = datetime.fromisoformat
        self.assertIsNone(panel.lookup(at(self.decision), "XLK"))
        row = panel.lookup(at("2025-01-03T09:30:00-05:00"), "XLK")
        self.assertAlmostEqual(0.014, row["prediction"])
        self.assertEqual(row["spy_prediction"], 0.01)
        self.assertEqual(row["run_id"], panel.run_id)
        self.assertIsNone(panel.lookup(at(self.end), "XLK"))
        self.assertIsNone(panel.lookup(at(self.start), "XLC"))
        self.assertIsNone(panel.lookup(at(self.start), "UNKNOWN"))
        self.assertRaises(ValueError, panel.lookup, datetime(2025, 1, 6), "XLK")
        self.assertRaises(ValueError, panel.lookup, datetime(2026, 1, 1, tzinfo=timezone.utc), "XLK")

    def test_absent_or_mismatched_prediction(self):
        self.market["prediction"] = None
        self.assertFalse(self.panel().rows["XLK"])
        self.market["prediction"] = 0.01
        self.industry["lead_forecast"]["XLK"].pop("own_spy")
        self.assertFalse(self.panel().rows["XLK"])
        self.industry["lead_forecast"]["XLK"]["own_spy"] = nan
        self.assertRaises(ValueError, self.panel)
        self.industry["lead_forecast"]["XLK"]["own_spy"] = 0.024
        self.market["end_at"] = self.calendar[self.days[4]][1]
        self.assertRaises(ValueError, self.panel)
        self.market["end_at"] = self.end
        self.market["features_available_at"] = self.start
        self.assertRaises(ValueError, self.panel)

    def test_future_release_does_not_change_common_history(self):
        future = dict(self.industry, session=self.days[2], decision_at=self.calendar[self.days[2]][2])
        result = list(supplier._pair(self.calendar, [self.market], [self.industry, future], self.sectors))
        self.assertEqual(self.panel().rows["XLK"], result)
        with self.assertRaises(ValueError):
            list(supplier._pair(self.calendar, [self.market], [self.industry]*2, self.sectors))
