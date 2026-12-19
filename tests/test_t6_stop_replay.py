"""Synthetic execution checks for frozen T6 emergency sell lines."""
import unittest
from dataclasses import replace
from decimal import Decimal

from tickmark.t6_execution import execution_terms, quote
from tickmark.t6_stop_replay import PriceEvent, StopSession, replay_stop_lines


DATES = ("2025-07-02", "2025-07-03", "2025-07-07", "2025-07-08", "2025-07-09")
FIRST = DATES[0]
TERMS = {"freshness_seconds": 5, "latency_seconds": 2, "participation": "1", "fee_bps": "10", "lot": "1"}


def stamp(day, hour):
    return f"{day}T{hour}+00:00"


def sessions(split="2"):
    return [StopSession(day, stamp(day, "13:30:00"), stamp(day, "17:00:00" if i == 1 else "20:00:00"),
                        split if i == 0 else "1", stamp(day, "13:29:00"), True, True)
            for i, day in enumerate(DATES)]


def book(clock, bid=None, size=None, identity=None, *, state="trading", available=None):
    return quote({"observed_at": stamp(FIRST, clock), "available_at": stamp(FIRST, available or clock),
                  "state": state, "bid": bid, "bid_size": size, "bid_liquidity_id": identity})


def replay(**changes):
    inputs = {"decision_at": "2025-07-01T20:05:00+00:00", "reference_price": "100",
              "line_prices": {"fixed_5pct": "95", "volatility_2x": "94", "history_q10": "93"},
              "sessions": sessions(), "price_events": {
                  FIRST: [PriceEvent("official_open", "44.50", stamp(FIRST, "13:34:00"),
                                     stamp(FIRST, "13:34:02"))]},
              "quotes": {}, "initial_quantity": "10", "sell_quantity": "6", "terminal_price": "56",
              "terms": execution_terms(TERMS)}
    return replay_stop_lines(**(inputs | changes))


class StopReplayTests(unittest.TestCase):
    def test_gap_crossing_all_lines_uses_one_execution_path_and_marks_residual(self):
        out = replay(quotes={FIRST: [book("13:30:00", "47", "100", "old"),
                                     book("13:34:03", state="halted"),
                                     book("13:34:04", "44", "4", "one"),
                                     book("13:34:05", "44", "4", "one"),
                                     book("13:34:06", "45", "2", "two")]})
        self.assertEqual(out["hold"]["terminal_wealth"], Decimal(1120))
        fixed = out["stops"]["fixed_5pct"]
        self.assertEqual(fixed["trigger"]["confirmed_at"], stamp(FIRST, "13:34:02"))
        self.assertEqual(fixed["trigger"]["current_unit_line"], Decimal("47.5"))
        self.assertEqual(fixed["trigger"]["open_gap_per_reference_share"], Decimal(6))
        self.assertEqual(fixed["first_bid"]["at"], stamp(FIRST, "13:34:04"))
        self.assertEqual(fixed["fills"], out["stops"]["history_q10"]["fills"])
        self.assertEqual(fixed["status"], "partial")
        self.assertEqual([fill["quantity"] for fill in fixed["fills"]], [Decimal(4), Decimal(2)])
        self.assertEqual(fixed["unfilled_sell_quantity"], Decimal(3))
        self.assertEqual(fixed["residual_position"], Decimal(7))
        self.assertEqual(fixed["fees"], Decimal("0.266"))
        self.assertEqual(fixed["terminal_wealth"], Decimal("1049.734"))
        self.assertEqual(fixed["net_loss"], Decimal("-0.049734"))
        self.assertEqual(fixed["sell_rebound_cost"], Decimal(70))

    def test_known_no_fill_holds_and_missing_quote_evidence_is_unscored(self):
        halt = book("13:34:04", state="halted")
        known = replay(quotes={FIRST: [halt]})
        result = known["stops"]["fixed_5pct"]
        self.assertEqual(result["status"], "no_fill")
        self.assertEqual(result["net_loss"], known["hold"]["net_loss"])
        incomplete = sessions()
        incomplete[0] = replace(incomplete[0], quotes_complete=False)
        result = replay(sessions=incomplete, quotes={FIRST: [halt]})["stops"]["fixed_5pct"]
        self.assertEqual(result["status"], "execution_unknown")
        self.assertIsNone(result["net_loss"])

    def test_calendar_terminal_and_daily_low_do_not_create_fills(self):
        open_and_close = stamp(DATES[-1], "13:30:00"), stamp(DATES[-1], "20:00:00")
        late = PriceEvent("regular_trade", "44", open_and_close[0], open_and_close[1])
        result = replay(price_events={DATES[-1]: [late]})["stops"]["fixed_5pct"]
        self.assertEqual(result["status"], "trigger_unknown")
        daily_low = replace(late, source="daily_low")
        with self.assertRaisesRegex(ValueError, "certified official open or regular-session trade"):
            replay(price_events={DATES[-1]: [daily_low]})
        with self.assertRaisesRegex(ValueError, "exactly five"):
            replay(sessions=sessions()[:-1])

    def test_unavailable_split_bridge_and_late_or_stale_bid(self):
        delayed = sessions()
        delayed[0] = replace(delayed[0], split_available_at=stamp(FIRST, "13:34:10"))
        quotes = {FIRST: [book("13:34:01", "44", "30", "stale"),
                          book("13:34:14", "45", "12", "fresh"),
                          book("13:34:02", "43", "20", "late_old", available="13:34:15")]}
        result = replay(sessions=delayed, quotes=quotes)["stops"]["fixed_5pct"]
        self.assertEqual(result["trigger"]["confirmed_at"], stamp(FIRST, "13:34:10"))
        self.assertEqual(result["first_bid"]["at"], stamp(FIRST, "13:34:14"))
        self.assertEqual(result["status"], "filled")
        delayed[0] = replace(delayed[0], split_ratio=None, split_available_at=None)
        result = replay(sessions=delayed, quotes=quotes)["stops"]["fixed_5pct"]
        self.assertEqual(result["status"], "trigger_unknown")
        self.assertIsNone(result["net_loss"])

    def test_split_and_no_split_economics_equal(self):
        split = replay(quotes={FIRST: [book("13:34:04", "44", "4", "one")]})
        same_event = PriceEvent("official_open", "89", stamp(FIRST, "13:34:00"), stamp(FIRST, "13:34:02"))
        plain = replay(sessions=sessions("1"), terminal_price="112", price_events={FIRST: [same_event]},
                       quotes={FIRST: [book("13:34:04", "88", "2", "one")]})
        self.assertEqual(split["hold"], plain["hold"])
        fields = ("net_loss", "terminal_wealth", "residual_position", "sell_rebound_cost", "fees")
        for field in fields:
            self.assertEqual(split["stops"]["fixed_5pct"][field], plain["stops"]["fixed_5pct"][field])


if __name__ == "__main__":
    unittest.main()
