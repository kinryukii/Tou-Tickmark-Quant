from datetime import datetime, timedelta, timezone
from statistics import pstdev
import unittest

from tickmark import t5_features as features
from tickmark.t4_samples import prepare_minutes


class T5FeatureTest(unittest.TestCase):
    def setUp(self):
        self.open = datetime(2024, 4, 15, 13, 30, tzinfo=timezone.utc)
        self.close = self.open + timedelta(hours=6, minutes=30)
        self.review = self.open + timedelta(hours=1)
        self.asset = "example"
        self.provenance = dict(asset=self.asset, source="feed", clock_evidence="clock-version",
                               vintage_evidence="archive-version", session_open=self.open, session_close=self.close,
                               decision_at=self.review)

    def bars(self, count=60):
        result = []
        for index in range(count):
            start = self.open + timedelta(minutes=index)
            end = start + timedelta(minutes=1)
            result.append(dict(asset=self.asset, session=start.date().isoformat(), start_at=start.isoformat(),
                               end_at=end.isoformat(), published_at=end.isoformat(), status="observed",
                               source="feed", open=100 + index, close=101 + index, volume=2))
        return result

    def test_minute_complete_and_explicit_turnover_proxy(self):
        bars = self.bars()
        prepared = prepare_minutes(asset=self.asset, session_open=self.open, session_close=self.close, minutes=bars)
        row = features.minute_projection(bars=prepared, **self.provenance)
        self.assertAlmostEqual(row["minute_return_30m"], 160/130-1)
        self.assertEqual(row["minute_dollar_volume_30m"], 2*sum(range(131, 161)))
        self.assertEqual(row["dollar_volume_basis"], "sum_minute_close_times_shares_usd")
        self.assertEqual(row["known_at"], self.review.isoformat())

    def test_late_tail_shifts_and_future_print_does_not_change_result(self):
        bars = self.bars(62)
        bars[59]["published_at"] = (self.review + timedelta(seconds=1)).isoformat()
        row = features.minute_projection(bars=bars, **self.provenance)
        self.assertAlmostEqual(row["minute_return_30m"], 159/129-1)
        self.assertEqual(row["end_at"], (self.review-timedelta(minutes=1)).isoformat())
        for bar in bars[59:]:
            bar.update(close=0.1, open=1, volume=100000)
        self.assertEqual(row, features.minute_projection(bars=iter(bars), **self.provenance))

    def test_minute_gap_and_halt_and_wrong_source(self):
        bars = self.bars()
        bars[40].update(status="missing", published_at=None)
        with self.assertRaises(LookupError):
            features.minute_projection(bars=bars, **self.provenance)
        bars[40].update(status="halt", close=None, volume=0, halt_evidence="halt-notice",
                        published_at=bars[40]["end_at"])
        row = features.minute_projection(bars=bars, **self.provenance)
        self.assertEqual(row["minute_dollar_volume_30m"], 2*(sum(range(131,161))-141))
        bars[59].update(status="zero", volume=0, close=None)
        with self.assertRaisesRegex(LookupError, "endpoint"):
            features.minute_projection(bars=bars, **self.provenance)
        bars[40]["source"] = "wrong"
        with self.assertRaisesRegex(ValueError, "source"):
            features.minute_projection(bars=bars, **self.provenance)

    def test_late_at_open_does_not_reach_into_previous_day(self):
        bars = self.bars(30)
        bars[-1]["published_at"] = (self.open+timedelta(minutes=31)).isoformat()
        with self.assertRaisesRegex(LookupError, "insufficient"):
            features.minute_projection(bars=bars, **{**self.provenance, "decision_at": self.open+timedelta(minutes=30)})

    def daily_inputs(self):
        sessions, prices = {}, {}
        day = self.open-timedelta(days=39)
        levels = []
        while day <= self.open:
            if day.weekday() < 5:
                d = day.date().isoformat()
                close = day + timedelta(hours=6, minutes=30)
                published = (close + timedelta(minutes=2)).isoformat()
                sessions[d] = (day.isoformat(), close.isoformat(), published)
                levels.append(100.0 + len(levels)**2)
                prices[self.asset, d] = [dict(asset=self.asset, session=d, currency="USD", price_basis="as_traded",
                                               action_source="actions", tri_close=levels[-1], published_at=published)]
            day += timedelta(days=1)
        return sessions, prices, levels

    def test_daily_uses_last_21_sessions_and_only_released_versions(self):
        sessions, prices, levels = self.daily_inputs()
        days = sorted(sessions)
        args = dict(asset=self.asset, decision_at=self.review, sessions=sessions, prices=prices, source="daily-id",
                    session_days=days)
        row = features.daily_projection(**args)
        returns = [b/a-1 for a,b in zip(levels[-22:-2], levels[-21:-1])]
        self.assertAlmostEqual(row["daily_return_1d"], returns[-1])
        self.assertAlmostEqual(row["daily_volatility_20d"], pstdev(returns))
        self.assertEqual(row["end_at"], sessions[days[-2]][1])
        prices[self.asset, days[-2]].append({**prices[self.asset, days[-2]][0], "tri_close": 1800,
                                            "published_at": (self.review+timedelta(seconds=1)).isoformat()})
        self.assertEqual(features.daily_projection(**args), row)
        prices[self.asset, days[-2]][1]["published_at"] = self.review.isoformat()
        self.assertNotEqual(features.daily_projection(**args)["daily_return_1d"], row["daily_return_1d"])
        del prices[self.asset, days[-3]]
        with self.assertRaises(LookupError):
            features.daily_projection(**args)

    def test_daily_previous_session_must_be_available(self):
        sessions, prices, _ = self.daily_inputs()
        prior = sorted(sessions)[-2]
        args = dict(asset=self.asset, decision_at=self.review, sessions=sessions, prices=prices,
                    source="daily-id")
        prices[self.asset, prior][0]["published_at"] = (self.review + timedelta(seconds=1)).isoformat()
        with self.assertRaises(LookupError):
            features.daily_projection(**args)
        del prices[self.asset, prior]
        with self.assertRaises(LookupError):
            features.daily_projection(**args)

    def test_freeze_before_consuming_minute_iterator(self):
        def forbidden():
            raise AssertionError("source was touched beyond the freeze")
            yield
        with self.assertRaisesRegex(ValueError, "freeze"):
            features.minute_projection(bars=forbidden(), cutoff="2024-04-15", **self.provenance)
