"""Regression tests for the registered daily lag and label maturity in T1 historical replay."""
from datetime import date, timedelta
import unittest

from tickmark import t1_history


class HistoricalT1Test(unittest.TestCase):
    def test_daily_lag_and_label_clocks(self):
        days = []
        cursor = date(2024, 1, 2)
        while len(days) < 76:
            if cursor.weekday() < 5:
                days.append(cursor.isoformat())
            cursor += timedelta(days=1)
        calendar = {day: (day+"T14:30:00+00:00", day+"T21:00:00+00:00", day+"T21:05:00+00:00") for day in days}
        quotes = {("SPY",day): dict(open=i+90., close=i+91., volume=500, tri_open=i+90., tri_close=i+91.,
                                    turnover_source="fixture") for i, day in enumerate(days)}
        members = {day: {"a": None} for day in days}
        daily = {(day,None): (.5,.01,1) for day in days}
        minutes = {(day,None): (.002,.01,1) for day in days}
        def point():
            rows = t1_history._assemble(calendar, quotes, members, daily, minutes, "fixture")
            return next(row for row in rows if row["asset"]=="SPY")
        a = point()
        self.assertEqual(a["decision_at"], calendar[days[61]][2])
        self.assertEqual(a["available_at"], calendar[days[62]][0])
        self.assertEqual(a["label_available_at"], calendar[days[67]][0])
        self.assertAlmostEqual(a["own_return"], (66+91)/(62+90)-1)
        self.assertIsNotNone(a["features"])
        quotes["SPY",days[61]]["tri_close"] *= 2
        quotes["SPY",days[66]]["tri_close"] *= 2
        b = point()
        self.assertEqual(a["features"], b["features"])
        self.assertNotEqual(a["own_return"], b["own_return"])
        quotes["SPY",days[59]]["turnover_source"] = "different"
        self.assertEqual(point()["missing_reason"], "incomparable historical turnover sources")
        legacy = t1_history._assemble(calendar, quotes, members, daily, minutes, "fixture")
        expanded = t1_history._assemble(calendar, quotes, members, daily, minutes, "fixture", expanded=True)
        self.assertEqual(len(expanded) - len(legacy), 61 * len(t1_history.OBJECTS))
        early = next(row for row in expanded if row["asset"] == "SPY")
        self.assertEqual(early["decision_at"], calendar[days[0]][2])
        self.assertEqual(early["label_available_at"], calendar[days[6]][0])
        self.assertIsNotNone(early["own_return"])
        self.assertIsNone(early["features"])
        self.assertEqual(early["missing_reason"], "insufficient 60-session history")
        restored = [{**row, "feature_version": t1_history.FEATURE_VERSION}
                    for row in expanded if row["decision_at"] >= a["decision_at"]]
        self.assertEqual(legacy, restored)
