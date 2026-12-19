from datetime import date, timedelta
import unittest

from tickmark.t6_daily_risk import _stop_rows
from tickmark.t6_open_history import diagnose, signed_gap, thresholds


def _bar(at, open=100., close=100., split=1.):
    return {"published_at": at, "open": open, "close": close, "split_ratio": split,
            "high": max(open, close), "low": min(open, close), "volume": 100.}


class T6DailyRiskTest(unittest.TestCase):
    def test_adjacent_window_revision_boundary_and_split_equivalence(self):
        opens = list(range(0, 1300, 10))
        base = [[_bar(at + 7)] for at in opens]
        revised = [*base]
        for i in range(70, 90):
            revised[i] = [*base[i], _bar(opens[100], open=106.)]
        plain = list(thresholds(base, opens))
        updated = list(thresholds(revised, opens))
        self.assertEqual(plain[:101], updated[:101])
        self.assertEqual(updated[61][0], (60, 0., 0., None))
        self.assertEqual(updated[129][0][0], 120)
        self.assertAlmostEqual(updated[101][0][1], .06)
        self.assertEqual(signed_gap(_bar(0), _bar(10, open=50., close=50., split=2.)), 0.)
        self.assertIsNone(signed_gap(None, _bar(10)))

    def test_strict_threshold_and_postclose_diagnostic_unit(self):
        previous = _bar(10)
        opening = [_bar(26, open=54.5, close=52., split=2.)]
        gap = signed_gap(previous, opening[0])
        equal = diagnose("X", "d", 20, 25, (120, gap, .025, None), previous, opening)
        self.assertFalse(equal["daily_abnormal"])
        hit = diagnose("X", "d", 20, 25, (120, .04, .025, None), previous, opening)
        self.assertTrue(hit["daily_abnormal"])
        self.assertFalse(hit["timely_open_confirmed"])
        self.assertEqual(hit["daily_vintage_available_at"], 26)
        self.assertAlmostEqual(hit["postclose_release_in_as_traded_units"], 51.25)

    def test_stop_keeps_reference_unit_when_split_bridge_is_unverified(self):
        days = [(date(2025, 3, 3) + timedelta(days=i)).isoformat() for i in (0, 1, 2, 3, 4, 7, 8)]
        sessions = {day: tuple(f"{day}T{clock}+00:00" for clock in ("14:30:00", "21:00:00", "21:05:00"))
                    for day in days}
        first = _bar(sessions[days[0]][1])
        versions = [[first], *([[]] * 6)]
        prices = {("X", days[0]): [first]}
        member = [{"valid_from": days[0], "valid_to": days[-1], "published_at": sessions[days[0]][0]}]
        row, = _stop_rows("X", sessions, days, versions, prices, member, 1, 2)
        self.assertEqual(row["fixed_5pct"]["reference_unit_price"], 95.)
        self.assertIsNone(row["fixed_5pct"]["price"])
        self.assertIsNone(row["fixed_5pct"]["daily_touch"])
        self.assertEqual(row["fixed_5pct"]["reason"], "unverified_split_bridge")
        self.assertEqual(row["starts_at"], sessions[days[2]][0])
        self.assertEqual(row["expires_at"], sessions[days[-1]][1])


if __name__ == "__main__":
    unittest.main()
