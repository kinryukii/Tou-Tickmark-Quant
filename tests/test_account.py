"""Synthetic order, settlement, entitlement and tax examples for the public account API."""
import unittest
from decimal import Decimal as D

from tickmark.account import Account, COST_SCENARIOS, targets_from_scores


def trade(account, name, asset, target, price, year=2024, fee_bps=0):
    order = account.order_for_target(name, asset, target, price, fee_bps)
    if not order:
        raise AssertionError("fixture expected an order")
    return account.simulate_fill("f" + name, name, price, 1000000, year,
                                 participation=1, slippage_bps=0, fee_bps=fee_bps)


class AccountTests(unittest.TestCase):
    def test_full_switch_and_unsettled_sales(self):
        a = Account(1000)
        trade(a, "open", "A", 100, 10)
        order = a.order_for_target("reduce", "A", 60, 10)
        self.assertEqual(D(order["quantity"]), D(40))
        fill = a.simulate_fill("f1", "reduce", 10, 150, 2024, slippage_bps=0, fee_bps=0)
        self.assertEqual(D(fill["quantity"]), 15)
        self.assertEqual(a.positions["A"], 85)
        self.assertEqual(a.working("A", "sell"), 25)
        self.assertIsNone(a.order_for_target("second", "A", 60, 10))
        self.assertIsNone(a.order_for_target("rotate", "B", 15, 10))
        self.assertEqual(a.snapshot({"A": 10})["nav_after_tax"], 1000)
        a.apply({"id": "s1", "type": "settle", "fill_id": "f1"})
        trade(a, "rotate", "B", 15, 10)
        marks = {"A": 10, "B": 10}
        self.assertEqual(Account.replay(1000, a.events).snapshot(marks), a.snapshot(marks))

    def test_cancel_waits_for_cumulative_final_and_late_fills(self):
        a = Account(1000)
        a.order_for_target("o", "A", 100, 10)
        a.apply({"id": "req", "type": "cancel_request", "order_id": "o"})
        self.assertEqual(a.available_cash, 0)
        self.assertIsNone(a.order_for_target("other", "A", 0, 10))
        a.apply({"id": "confirmed", "type": "cancel_confirm", "order_id": "o", "final_filled": 15})
        self.assertEqual(a.available_cash, 850)
        fill = a.simulate_fill("late", "o", 10, 10000, 2024, slippage_bps=0, fee_bps=0)
        self.assertEqual(D(fill["quantity"]), 15)
        self.assertFalse(a.apply(dict(fill)))
        before = a.snapshot({"A": 10})
        with self.assertRaises(ValueError):
            a.apply(dict(fill, id="extra"))
        with self.assertRaises(ValueError):
            a.apply(dict(fill, price="7"))
        self.assertEqual(a.snapshot({"A": 10}), before)
        self.assertEqual(len(a.events), 4)

    def test_annual_netting_fees_tax_basis_and_prior_year(self):
        a = Account(1000)
        trade(a, "buy1", "A", 10, 10)
        trade(a, "sell1", "A", 0, 12)
        self.assertEqual(a.capital_tax, 4)
        trade(a, "buy2", "B", 10, 10)
        trade(a, "sell2", "B", 0, 9)
        self.assertEqual(a.capital_tax, 2)
        trade(a, "buy3", "C", 10, 10, 2025)
        trade(a, "sell3", "C", 0, 8, 2025)
        self.assertEqual(a.capital_tax, 2)
        trade(a, "buy4", "D", 2, 20, 2025, fee_bps=10)
        self.assertEqual(a.basis["D"], D("40.04"))
        trade(a, "sell4", "D", D("1.5"), 25, 2025, fee_bps=10)
        self.assertEqual(a.basis["D"], D("30.03"))
        self.assertEqual(a.realized_by_year[2025], D("-17.5225"))

    def test_dividend_entitlement_precedes_payment_and_split(self):
        a = Account(30)
        trade(a, "open", "A", D("1.5"), 20)
        a.apply({"id": "ex", "type": "dividend_right", "asset": "A", "category": "us_ordinary_treaty",
                 "per_share": 2})
        self.assertEqual(a.available_cash, 0)
        self.assertEqual(a.snapshot({"A": 18})["nav_after_cost"], 30)
        self.assertEqual(a.snapshot({"A": 18})["nav_after_tax"], D("29.70"))
        a.order_for_target("sell", "A", 0, 18)
        a.apply({"id": "split", "type": "split", "asset": "A", "ratio": 2})
        self.assertEqual(a.working("A", "sell"), 3)
        self.assertEqual(a.basis["A"], 30)
        a.simulate_fill("sold", "sell", 9, 100, 2024, slippage_bps=0, fee_bps=0)
        a.apply({"id": "pay", "type": "dividend_pay", "right_id": "ex"})
        self.assertEqual(a.available_cash, D("2.70"))
        self.assertEqual(a.snapshot({})["nav_after_tax"], D("29.70"))

    def test_scenarios_quantity_limit_fraction_and_fee_attribution(self):
        result = []
        for case in COST_SCENARIOS.values():
            a = Account(100)
            a.order_for_target("o", "A", 20, 11, case["fee_bps"])
            fill = a.simulate_fill("f", "o", 10, D("12.5"), 2024, **case)
            self.assertEqual(D(fill["quantity"]), D("1.25"))
            snap = a.snapshot({"A": 10})
            self.assertEqual(snap["nav_gross"], 100)
            self.assertEqual(snap["nav_gross"] - snap["nav_after_cost"], snap["fees"] + snap["slippage"])
            self.assertEqual(snap["nav_after_cost"], snap["nav_after_tax"])
            self.assertEqual(Account.replay(100, a.events).snapshot({"A": 10}), snap)
            result.append(snap["nav_after_cost"])
        self.assertGreater(result[0], result[1])

    def test_volume_is_shared_across_live_orders_and_replay(self):
        a = Account(1000)
        a.order_for_target("first", "A", 4, 10)
        a.order_for_target("second", "A", 20, 10)
        settings = dict(window_id="w", fee_bps=0, slippage_bps=0)
        f1 = a.simulate_fill("f1", "first", 10, 100, 2024, **settings)
        f2 = a.simulate_fill("f2", "second", 10, 100, 2024, **settings)
        self.assertEqual((D(f1["quantity"]), D(f2["quantity"])), (4, 6))
        a = Account.replay(1000, a.events)
        self.assertIsNone(a.simulate_fill("extra", "second", 10, 100, 2024, **settings))
        with self.assertRaises(ValueError):
            a.apply(dict(f2, id="bad", quantity="1"))
        self.assertEqual(a.positions["A"], 10)

    def test_target_generation_zero_cash_negative_missing_and_unsupported(self):
        self.assertEqual(targets_from_scores({"A": -1, "B": None}, {}, 100), {"A": 0, "B": 0})
        self.assertEqual(targets_from_scores({"A": 1, "B": 2}, {"A": 12, "B": 8}, 100, "0.1"),
                         {"A": D("4.1"), "B": D("6.2")})
        a = Account(100)
        a.order_for_target("o", "A", 100, 10)
        self.assertIsNone(a.simulate_fill("no_market", "o", 10, 0, 2024))
        self.assertIsNone(a.simulate_fill("limit", "o", 12, 1000, 2024))
        with self.assertRaises(ValueError):
            a.apply(dict(id="short", type="order", side="sell", asset="A", quantity=1, limit_price=10))
        with self.assertRaises(ValueError):
            a.apply(dict(id="lever", type="order", side="buy", asset="B", quantity=1, limit_price=10))
        self.assertEqual(len(a.events), 1)


if __name__ == "__main__":
    unittest.main()
