import unittest

from tickmark.attribution import account_contributions
from tickmark.account import Account


START = "2024-01-02T15:00:00Z"
SPLIT = "2024-01-03T14:30:00Z"
MOVE = "2024-01-04T14:30:00Z"
LATE = "2024-01-04T19:00:00Z"
END = "2024-01-05T21:00:00Z"


def quote(at, price, asset="X"):
    return dict(at=at, asset=asset, kind="close", price=price, currency="USD", price_basis="as_traded")


def event(key, kind, at, **kwargs):
    return dict(id=key, type=kind, at=at, **kwargs)


def example():
    order = event("sell-X", "order", MOVE, asset="X", side="sell", quantity=2, limit_price=50, fee_bps=0)
    fill = event("late-fill", "fill", LATE, order_id="sell-X", quantity=1, price=54,
                 reference_price=55, fee=".5", year=2024)
    return [
        event("buy-X", "order", START, asset="X", side="buy", quantity=2, limit_price=102, fee_bps=0),
        event("buy-fill", "fill", START, order_id="buy-X", quantity=2, price=101, reference_price=100,
              fee=1, year=2024),
        event("split", "split", SPLIT, asset="X", ratio=2),
        event("right", "dividend_right", SPLIT, asset="X", per_share=1, category="us_ordinary_treaty"),
        order, event("cancel", "cancel_request", MOVE, order_id="sell-X"),
        event("ack", "cancel_confirm", MOVE, order_id="sell-X", final_filled=1),
        fill, dict(fill),
        event("pay", "dividend_pay", END, right_id="right"),
    ]


def metrics(events, marks):
    acct = Account.replay(1000, events)
    return {**{k: float(v) for k, v in acct.snapshot(marks).items() if k.startswith("nav_")},
            "first_decision": START, "end_at": END, "initial_cash": 1000, "terminal_stale_assets": ["X"]}


class AttributionTest(unittest.TestCase):
    def test_cash_flow_and_time_varying_sector(self):
        journal = example()
        tape = [quote(START, 100), quote(SPLIT, 53), quote(MOVE, 55), quote(END, None)]
        meta = {"before": dict(asset="X", decision_at=START, market="US", sector="Old"),
                "after": dict(asset="X", decision_at=MOVE, market="US", sector="New")}
        result = account_contributions(journal, tape, meta, metrics(journal, {"X": 55}))
        r = result["by_security"]["X"]
        self.assertEqual(r["fills"], 2)
        for key, expected in {"terminal_shares": 3, "terminal_market_value": 165,
                              "buy_notional": 202, "sell_notional": 54, "holding_price_change": 20,
                              "fees": 1.5, "slippage": 3, "gross_dividends": 4,
                              "dividend_withholding": .4, "net_before_capital_tax": 19.1}.items():
            self.assertAlmostEqual(r[key], expected, msg=key)
        self.assertAlmostEqual(result["by_sector"]["Old"]["net_before_capital_tax"], 12.6)
        self.assertAlmostEqual(result["by_sector"]["New"]["net_before_capital_tax"], 6.5)
        self.assertAlmostEqual(result["by_market"]["US"]["net_before_capital_tax"], 19.1)
        self.assertAlmostEqual(result["annual_realized_gain_tax"]["2024"]["capital_tax"], .55)
        self.assertAlmostEqual(result["reconciliation"]["nav_change_after_tax"], 18.55)
        self.assertAlmostEqual(result["reconciliation"]["residual"], 0)
        self.assertEqual(result["scope"]["terminal_stale_assets"], ["X"])
        # Paying a receivable and releasing unsettled sale cash do not create another return.
        settled = journal + [event("settle", "settle", END, fill_id="late-fill")]
        self.assertEqual(result["by_security"], account_contributions(
            settled, tape, meta, metrics(settled, {"X": 55}))["by_security"])

    def test_sparse_quotes_after_split_and_unclassified_etf(self):
        journal = example()[:3]
        result = account_contributions(journal, [quote(START, 100), quote(SPLIT, None)],
                                       {}, metrics(journal, {"X": 50}))
        self.assertEqual(result["by_security"]["X"]["terminal_market_value"], 200)
        self.assertAlmostEqual(result["by_sector"]["unclassified"]["net_before_capital_tax"], -3)
        with self.assertRaisesRegex(ValueError, "saved account metric"):
            account_contributions(journal, [quote(START, 100), quote(SPLIT, None)],
                                  {}, metrics(journal, {"X": 70}))

    def test_terminal_cash_and_execution_reference_gap(self):
        journal = example()[:2] + [
            event("sell", "order", END, asset="X", side="sell", quantity=2, limit_price=90, fee_bps=0),
            event("sx", "fill", END, order_id="sell", quantity=2, price=105, reference_price=106,
                  fee=0, year=2024)]
        result = account_contributions(journal, [quote(START, 100), quote(END, 110)], {}, metrics(journal, {}))
        x = result["by_security"]["X"]
        self.assertEqual(x["terminal_market_value"], 0)
        self.assertEqual(x["holding_price_change"], 20)
        self.assertEqual(x["execution_reference_change"], -8)
        self.assertEqual(x["slippage"], 4)
        self.assertEqual(x["net_before_capital_tax"], 7)
        self.assertAlmostEqual(result["reconciliation"]["nav_change_after_tax"], 5.6)
        cash = account_contributions([], [quote(START, 100)], {}, metrics([], {}))
        self.assertEqual(cash["by_security"], {})
        self.assertEqual(cash["reconciliation"]["nav_change_after_tax"], 0)
